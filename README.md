# Orato ASR Hindi v1 Model Testing Guide

This workspace provides an automated setup and a testing script to run inference on the **`tryorato/orato-asr-hindi-v1`** model.

## Model Overview
- **Architecture**: Fine-tune of `Qwen/Qwen3-ASR-0.6B` (audio tower frozen).
- **Parameters**: ~0.8B total, ~0.6B trained.
- **Domain**: Conversational speech, calling-domain (appointment booking, support, insurance, sales) in Hindi, English, and Hinglish.
- **Key Feature**: Must be loaded using the custom `qwen_asr` wrapper instead of `transformers.AutoModel` to prevent silent misbehavior.

---

## System Prerequisites
1. **Python**: Python 3.9 - 3.12 (64-bit) must be installed and added to your `PATH`.
2. **GPU (Optional but highly recommended)**: An NVIDIA GPU with CUDA installed (e.g., CUDA 12.1 or higher) for fast inference. Without a GPU, the model will run on the CPU (slower).
3. **Hugging Face Account Access**: Since this is a gated model, make sure you are logged in to Hugging Face or have your user access token ready.

---

## Step 1: Environment Setup
We have included a batch file `setup_env.bat` to automate creating a virtual environment and installing all required Python dependencies.

1. Double-click or run `setup_env.bat` in your terminal.
2. The script automatically detects if **`uv`** (Astral's fast Python tool) is installed:
   - **If `uv` is found**: It uses `uv` for ultra-fast creation of the virtual environment and package installation.
   - **If `uv` is not found**: It falls back to the standard Python / `py` launcher.
3. The script will:
   - Create a virtual environment under `.venv/`.
   - Install PyTorch (with CUDA support by default, falling back to CPU if needed).
   - Install `qwen-asr`, `librosa`, and `soundfile` for audio preprocessing.

---

## Step 2: Authenticating with Hugging Face (Optional/If Gated)
If you get permission errors when downloading the model, authenticate your local shell:
1. Activate the environment:
   ```cmd
   .venv\Scripts\activate
   ```
2. Install Hugging Face CLI:
   ```bash
   pip install huggingface_hub
   ```
3. Run the login command and paste your Hugging Face Token:
   ```bash
   huggingface-cli login
   ```

---

## Step 3: Running the ASR Model
Once setup is complete, you can run the test script `test_asr.py` with your audio files.

1. Activate your virtual environment (if not already done):
   ```cmd
   .venv\Scripts\activate
   ```
2. Run the script by pointing to a local audio file (supports `.wav`, `.mp3`, `.m4a`, etc.):
   ```bash
   python test_asr.py --audio "path/to/your/audio.wav"
   ```

### Command-line Arguments
- `--audio`: **[Required]** Path to your local audio file.
- `--language`: Target speech language (Default: `Hindi`. Supports: `English`, `Hinglish`).
- `--device`: Target device to run on (Default: Auto-detects `cuda` if available, otherwise defaults to `cpu`).
- `--context`: Optional words or phrases to bias/guide transcription (e.g. `--context "Nirbhay"`).

---

## Model Benchmark Results (WER Comparison)
Here is how `Orato ASR` compares with the standard Hindi ASR market on key benchmarks (lower WER is better):

| System | FLEURS | CommonVoice | IndicTTS | Kathbath | Kathbath-Hard | Gramvaani | Lahaja |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Orato ASR (Fine-Tuned)** | **16.98** | **20.63** | **13.23** | **11.49** | **13.21** | **37.66** | **18.68** |
| Azure STT | 24.30 | 14.60 | — | 13.60 | 15.10 | 42.30 | 28.60 |
| Google STT | 19.40 | 20.80 | 18.30 | 14.30 | 16.70 | 59.90 | — |
| IndicWhisper | 11.40 | 15.00 | 7.60 | 10.30 | 12.00 | 26.80 | — |
| Sarvam Saarika | 16.00 | 18.21 | 15.37 | — | — | — | — |
| Whisper large-v3 | — | — | — | — | — | — | 32.40 |

---

## Troubleshooting & Tips
- **Out of Memory (OOM) on GPU**: If you run out of GPU memory, try forcing the CPU mode by passing `--device cpu`.
- **Audio Loading Failure**: Ensure your audio file is not corrupted and is in a standard format supported by `soundfile` or `librosa`.
- **First-run Delay**: The first time you run the script, it will download the model files (~1.6 GB) from Hugging Face. Subsequent runs will load instantly from cache.

---

## Model Observations & ASR Feedback

During the initial testing of the model with the provided sample audio, we observed several key behaviors regarding its accuracy and compatibility:

### 1. Audio Loading and Warnings
- **Observation**: When loading the `.mpeg` file, `librosa` reported an warning: `Note: Illegal Audio-MPEG-Header... Hit end of (available) data during resync`.
- **Feedback**: The file was decoded successfully, but these warnings indicate trailing padding or tag mismatches common in compressed MPEG formats. 
- **Recommendation**: For production telephony systems, convert input streams to standard **16kHz 16-bit Mono WAV** files. This eliminates decoding overhead and removes header warnings entirely.

### 2. Code-Switching & Hinglish Capability
- **Observation**: The model successfully transcribed code-switched Hindi-English speech (e.g., transcribing `हैलो मेरा नाम... स्टूडेंट हूँ... ठीक है बाय बुड्नाइट`).
- **Feedback**: It handles conversational Hinglish very well. It phonetically represents English words like "Good night" as "बुड्नाइट", indicating it prioritizes Hindi script output.

### 3. Context Biasing & Proper Nouns
- **Observation**: 
  - *No Context*: The name "Nirbhay" was misheard as `निर्बेद` (Nirbed), and "computer student" was misheard as `कम्पटीशन स्टूडेंट` (competition student).
  - *With Context ("nirbhay")*: The name corrected to `निर्बेह` (Nirbeh), and "computer student" was successfully corrected to `कम्प्यूटर स्टूडेंट`.
- **Feedback**: 
  - Passing a word in the `context` parameter acts as a semantic anchor. It not only biases the target keyword but also raises the context-awareness of the model, correcting adjacent misheard words (like correcting "competition" to "computer").
  - The `context` argument must remain a single string (words separated by spaces/commas) when transcribing a single audio file. Passing a list of strings will trigger a PyTorch batch-size mismatch error.

