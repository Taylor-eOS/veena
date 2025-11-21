import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteria, StoppingCriteriaList
from snac import SNAC
import soundfile as sf
import numpy as np

class CallbackStoppingCriteria(StoppingCriteria):
    def __init__(self, callback):
        self.callback = callback

    def __call__(self, input_ids, scores, **kwargs):
        last_token = input_ids[0, -1].item()
        return self.callback(last_token)

class MaxTokensStoppingCriteria(StoppingCriteria):
    def __init__(self, max_total_tokens):
        self.max_total_tokens = max_total_tokens

    def __call__(self, input_ids, scores, **kwargs):
        return input_ids.shape[1] >= self.max_total_tokens

class VeenaAudioGenerator:
    def __init__(self, model_name="maya-research/veena-tts", snac_name="hubertsiuzdak/snac_24khz", use_4bit=True):
        torch.set_num_threads(1)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if use_4bit:
            quantization_config = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
            self.model = AutoModelForCausalLM.from_pretrained(model_name,quantization_config=quantization_config,device_map=None,trust_remote_code=True)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_name,torch_dtype=torch.bfloat16,device_map=None,trust_remote_code=True)
        self.model = self.model.to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name,trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.snac_model = SNAC.from_pretrained(snac_name).eval().to(self.device)
        self.START_OF_SPEECH_TOKEN = 128257
        self.END_OF_SPEECH_TOKEN = 128258
        self.START_OF_HUMAN_TOKEN = 128259
        self.END_OF_HUMAN_TOKEN = 128260
        self.START_OF_AI_TOKEN = 128261
        self.END_OF_AI_TOKEN = 128262
        self.AUDIO_CODE_BASE_OFFSET = 128266
        self.SNAC_TOKENS_PER_FRAME = 7

    def build_input_ids(self, text, speaker="kavya"):
        prompt = f"<spk_{speaker}> {text}"
        prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        input_tokens = [self.START_OF_HUMAN_TOKEN, *prompt_tokens, self.END_OF_HUMAN_TOKEN, self.START_OF_AI_TOKEN, self.START_OF_SPEECH_TOKEN]
        input_ids = torch.tensor([input_tokens], device=self.device)
        return input_ids, len(input_tokens)

    def extract_snac_tokens_from_generated(self, generated_ids):
        return [
            tid
            for tid in generated_ids
            if self.AUDIO_CODE_BASE_OFFSET <= tid < (self.AUDIO_CODE_BASE_OFFSET + self.SNAC_TOKENS_PER_FRAME * 4096)
        ]

    def unpack_snac_from_7(self, snac_tokens):
        if not snac_tokens or len(snac_tokens) % self.SNAC_TOKENS_PER_FRAME != 0:
            return [[], [], []]
        frames = len(snac_tokens) // self.SNAC_TOKENS_PER_FRAME
        l1, l2, l3 = [], [], []
        llm_codebook_offsets = [self.AUDIO_CODE_BASE_OFFSET + i * 4096 for i in range(7)]
        for i in range(frames):
            base = i * 7
            slots = snac_tokens[base : base + 7]
            l1.append((slots[0] - llm_codebook_offsets[0]) % 4096)
            l2.extend([(slots[1] - llm_codebook_offsets[1]) % 4096, (slots[4] - llm_codebook_offsets[4]) % 4096])
            l3.extend(
                [
                    (slots[2] - llm_codebook_offsets[2]) % 4096,
                    (slots[3] - llm_codebook_offsets[3]) % 4096,
                    (slots[5] - llm_codebook_offsets[5]) % 4096,
                    (slots[6] - llm_codebook_offsets[6]) % 4096,
                ]
            )
        return [l1, l2, l3]

    def decode_snac_tokens(self, codes_lvl):
        snac_device = next(self.snac_model.parameters()).device
        hierarchical_codes = []
        for lvl_codes in codes_lvl:
            tensor = torch.tensor(lvl_codes, dtype=torch.int32, device=snac_device).unsqueeze(0)
            if torch.any((tensor < 0) | (tensor > 4095)):
                raise ValueError("Invalid SNAC token values")
            hierarchical_codes.append(tensor)
        with torch.no_grad():
            audio_hat = self.snac_model.decode(hierarchical_codes)
        return audio_hat.squeeze().clamp(-1, 1).cpu().numpy()

    def generate_audio(self, text, speaker="kavya", temperature=0.4, top_p=0.9, max_audio_tokens=4096, consecutive_silence_limit=10):
        input_ids, input_len = self.build_input_ids(text, speaker)
        generated_tokens = []
        consecutive_silence_frames = 0
        def stop_cb(new_token_id):
            nonlocal generated_tokens, consecutive_silence_frames
            generated_tokens.append(new_token_id)
            if new_token_id == self.END_OF_SPEECH_TOKEN or new_token_id == self.END_OF_AI_TOKEN:
                return True
            if not (self.AUDIO_CODE_BASE_OFFSET <= new_token_id < (self.AUDIO_CODE_BASE_OFFSET + self.SNAC_TOKENS_PER_FRAME * 4096)):
                return False
            if len(generated_tokens) % self.SNAC_TOKENS_PER_FRAME != 0:
                return False
            coarse_code = (generated_tokens[-self.SNAC_TOKENS_PER_FRAME] - self.AUDIO_CODE_BASE_OFFSET) % 4096
            if coarse_code >= 2048:
                consecutive_silence_frames += 1
            else:
                consecutive_silence_frames = 0
            if consecutive_silence_frames >= consecutive_silence_limit:
                return True
            return False
        stopping = StoppingCriteriaList([CallbackStoppingCriteria(stop_cb), MaxTokensStoppingCriteria(input_len + max_audio_tokens)])
        with torch.no_grad():
            outputs = self.model.generate(input_ids,max_new_tokens=max_audio_tokens,do_sample=True,temperature=temperature,top_p=top_p,repetition_penalty=1.05,pad_token_id=self.tokenizer.pad_token_id,stopping_criteria=stopping)
        generated_ids = outputs[0, input_len:].tolist()
        snac_tokens = [tid for tid in generated_ids if self.AUDIO_CODE_BASE_OFFSET <= tid < (self.AUDIO_CODE_BASE_OFFSET + self.SNAC_TOKENS_PER_FRAME * 4096)]
        if len(snac_tokens) < self.SNAC_TOKENS_PER_FRAME:
            raise ValueError("Model generated almost no audio codes")
        if len(snac_tokens) % self.SNAC_TOKENS_PER_FRAME != 0:
            snac_tokens = snac_tokens[: -(len(snac_tokens) % self.SNAC_TOKENS_PER_FRAME)]
        frames = len(snac_tokens) // self.SNAC_TOKENS_PER_FRAME
        l1, l2, l3 = [], [], []
        llm_codebook_offsets = [self.AUDIO_CODE_BASE_OFFSET + i * 4096 for i in range(7)]
        for i in range(frames):
            base = i * 7
            slots = snac_tokens[base:base+7]
            l1.append((slots[0] - llm_codebook_offsets[0]) % 4096)
            l2.extend([(slots[1] - llm_codebook_offsets[1]) % 4096, (slots[4] - llm_codebook_offsets[4]) % 4096])
            l3.extend([(slots[2] - llm_codebook_offsets[2]) % 4096, (slots[3] - llm_codebook_offsets[3]) % 4096, (slots[5] - llm_codebook_offsets[5]) % 4096, (slots[6] - llm_codebook_offsets[6]) % 4096])
        snac_device = next(self.snac_model.parameters()).device
        codes_tensor = [torch.tensor(level, dtype=torch.long, device=snac_device).unsqueeze(0) for level in [l1, l2, l3]]
        with torch.no_grad():
            z_q = self.snac_model.quantizer.from_codes(codes_tensor)
            audio = self.snac_model.decoder(z_q)[0, 0].cpu().numpy()
        audio_abs = np.abs(audio)
        threshold = np.max(audio_abs) * 0.01 if audio_abs.size > 0 else 0
        if len(audio) > 2048:
            start_idx = np.where(audio_abs[2048:] > threshold)[0]
            if len(start_idx) > 0:
                start_idx = 2048 + start_idx[0] - 512
                start_idx = max(0, start_idx)
                audio = audio[start_idx:]
        end_idx = np.where(audio_abs > threshold)[0]
        if len(end_idx) > 0:
            end_idx = end_idx[-1] + 1024
            audio = audio[: end_idx + 1]
        return audio, snac_tokens

    def save_audio(self, audio, filename, rate=24000):
        sf.write(filename, audio, rate)

if __name__ == "__main__":
    gen = VeenaAudioGenerator()
    english = "Learned about new technology"
    audio, tokens = gen.generate_audio(english, speaker="agastya") #kavya, agastya, maitri, vinaya
    gen.save_audio(audio, "output.wav", 24000)

