import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration
from transformers.generation.streamers import BaseStreamer
import scipy.io.wavfile as wavfile
import time  # for timing


# -----------------------------
#   Progress Logger
# -----------------------------
class TokenLogger(BaseStreamer):
    def __init__(self, total_tokens, print_every=20):
        super().__init__()
        self.token_count = 0
        self.total_tokens = total_tokens
        self.print_every = print_every
        self.start_time = time.time()

    def put(self, value):
        self.token_count += 1
        now = time.time()
        elapsed = now - self.start_time

        if self.token_count > 0:
            t_per_token = elapsed / self.token_count
            remaining = self.total_tokens - self.token_count
            eta = t_per_token * remaining # Estimated Time of Arrival
        else:
            eta = 0

        if self.token_count % self.print_every == 0 or self.token_count == self.total_tokens:
            print(
                f"[MusicGen] Generated {self.token_count}/{self.total_tokens} "
                f"tokens ({elapsed:.1f} seconds, ETA {eta:.1f} sec)"
            )

    def end(self):
        total_time = time.time() - self.start_time
        print(
            f"[MusicGen] Generation complete. Total tokens: {self.token_count}, "
            f"Total time: {total_time:.1f} sec"
        )



# -----------------------------
#   Music Generation Function
# -----------------------------
def generate_music(prompt: str,
                   output_path: str = "musicgen_out.wav",
                   model_name: str = "facebook/musicgen-medium",
                   max_new_tokens: int = 512):

    # Select device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Info] Using device: {device}")

    # Load processor + model
    print(f"[Info] Loading model {model_name}")
    processor = AutoProcessor.from_pretrained(model_name)
    model = MusicgenForConditionalGeneration.from_pretrained(
        model_name,
        use_safetensors=True
    ).to(device)

    # Prepare inputs
    print(f"[Info] Preparing input prompt '{prompt}'")
    inputs = processor(text=[prompt], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Progress logger
    streamer = TokenLogger(total_tokens=max_new_tokens, print_every=20)

    # Estimated duration before starting
    est_seconds = 12 + max_new_tokens / 20 * 2.5
    print(f"[Info] Estimated duration: ~{est_seconds:.1f} seconds")
    print("[Info] Generating audio...")

    # Generate
    audio_tokens = model.generate(
        **inputs,
        do_sample=True,
        guidance_scale=3.0,
        max_new_tokens=max_new_tokens,
        streamer=streamer,
    )

    # Convert tokens → waveform
    sampling_rate = model.config.audio_encoder.sampling_rate
    audio_np = audio_tokens[0].cpu().numpy()

    # Save WAV output
    wavfile.write(output_path, rate=sampling_rate, data=audio_np.T)
    print(f"[Done] Saved music to: {output_path}")


# -----------------------------
#      Run Script
# -----------------------------
if __name__ == "__main__":
    prompt = "inspirational electronic music"
    generate_music(prompt, max_new_tokens=512*2)
