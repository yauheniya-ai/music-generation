# MusicGen Audio Generation Script

A Python script for generating music from text prompts using Meta's [MusicGen](https://huggingface.co/docs/transformers/model_doc/musicgen) model via Hugging Face Transformers. MusicGen is a single-stage transformer language model developed by Meta AI that generates high-quality music conditioned on text descriptions or audio prompts, trained on 20,000 hours of licensed music from ShutterStock, Pond5, and Meta's internal music collection. Their code is released under MIT license while the model weights are released under CC-BY-NC 4.0 (non-commercial use only), meaning the generated music can be used for research and personal projects but requires separate licensing for commercial applications.

<div align="center">
  <img src="./scripts/waveform_spectrogram.png" alt="Waveform (top) and spectrogram (bottom) for the generated music sample" />
  <br>
  <em>Fig. 1: Waveform (top) and spectrogram (bottom) for the generated music sample</em>
</div>

## Requirements

- Python 3.10+
- uv (Python package installer)

Install uv if you don't have it:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Install dependencies:
```bash
uv sync
```

## Usage

Run the script directly:
```bash
python main.py
```

## Parameters

- `prompt`: Text description of the music to generate
- `output_path`: Where to save the WAV file (default: "musicgen_out.wav")
- `model_name`: Which MusicGen model to use (default: "facebook/musicgen-medium")
- `max_new_tokens`: Length of generation - higher values = longer audio (default: 512)

## Models

Available models (in order of quality/size):
- `facebook/musicgen-small`
- `facebook/musicgen-medium` (default)
- `facebook/musicgen-large`

## System Information

Check your Mac's CPU and RAM:
```bash
echo "CPU: $(sysctl -n machdep.cpu.brand_string)"; \
echo "RAM: $(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 )) GB"
```

## Troubleshooting

If generation gets stuck or fails, clear the Hugging Face cache:
```bash
rm -rf ~/.cache/huggingface
rm -rf __pycache__
```

## Notes

- The script automatically uses Apple Silicon GPU (MPS) if available
- Generation progress is displayed every 20 tokens
- Approximate timing: 1024 tokens (20 seconds of generated music) takes 114 seconds on Apple M1 Pro
- Output is saved as a WAV file at 32kHz sample rate (20 sec of music -> 2.6 MB)

## Output

<div align="center">
  <img src="Screenshot.png" alt="MusicGen Model Loading and Generation Progress" />
  <br>
  <em>Fig. 2: MusicGen Model Loading and Generation Progress</em>
</div>


