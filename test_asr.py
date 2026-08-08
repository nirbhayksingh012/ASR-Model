import os
import argparse
import sys
import time

def parse_args():
    parser = argparse.ArgumentParser(description="Test tryorato/orato-asr-hindi-v1 model locally")
    parser.add_argument("--audio", type=str, required=True, help="Path to the audio file to transcribe")
    parser.add_argument("--language", type=str, default="Hindi", help="Language of the speech (e.g. Hindi, English, Hinglish)")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu"], help="Device to run on (cuda or cpu)")
    parser.add_argument("--context", type=str, default="", help="Context prompt or hotwords to bias transcription (e.g. 'Nirbhay')")
    return parser.parse_args()

def main():
    args = parse_args()
    
    if not os.path.exists(args.audio):
        print(f"[ERROR] Audio file not found at: {args.audio}")
        sys.exit(1)
        
    # Check dependencies
    try:
        import torch
        import qwen_asr
        import librosa
    except ImportError as e:
        print(f"[ERROR] Missing dependency: {e}")
        print("Please run setup_env.bat to install all required libraries first.")
        sys.exit(1)

    # Determine device
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"[*] Target device set to: {device.upper()}")

    # Determine dtype and attention implementation
    if device == "cuda":
        dtype = torch.bfloat16
        attn_implementation = "sdpa"
        print("[*] Loading with torch.bfloat16 and SDPA attention implementation")
    else:
        dtype = torch.float32
        attn_implementation = None
        print("[*] Loading with torch.float32 (Recommended for CPU)")

    # 1. Load the Audio
    print(f"[*] Loading audio file: {args.audio}...")
    start_time = time.time()
    try:
        # Load and resample to 16kHz (mono)
        wav, sr = librosa.load(args.audio, sr=16000, mono=True)
        print(f"[+] Audio loaded successfully. Duration: {len(wav)/sr:.2f} seconds.")
    except Exception as e:
        print(f"[ERROR] Failed to load audio file: {e}")
        sys.exit(1)

    # 2. Load the Model
    print("[*] Loading model 'tryorato/orato-asr-hindi-v1'...")
    model_load_start = time.time()
    try:
        # Load using the official wrapper class as requested
        wrapper = qwen_asr.Qwen3ASRModel.from_pretrained(
            "tryorato/orato-asr-hindi-v1",
            dtype=dtype,
            device_map=None,
            attn_implementation=attn_implementation,
        )
        
        # Explicitly move to the target device
        wrapper.model = wrapper.model.to(device)
        print(f"[+] Model loaded successfully in {time.time() - model_load_start:.2f} seconds.")
    except Exception as e:
        print(f"[ERROR] Failed to load the model: {e}")
        print("Please check your Hugging Face credentials if it's a gated model.")
        sys.exit(1)

    # 3. Perform Transcription
    print(f"[*] Transcribing audio (Language: {args.language})...")
    if args.context:
        print(f"[*] Biasing transcription with context: '{args.context}'")
    transcribe_start = time.time()
    try:
        # wrapper.transcribe accepts a tuple of (numpy array, sample rate)
        result = wrapper.transcribe(
            audio=(wav, 16000), 
            language=args.language,
            context=args.context
        )
        duration = time.time() - transcribe_start
        print(f"[+] Transcription finished in {duration:.2f} seconds.\n")
        
        print("================= TRANSCRIPTION RESULT =================")
        print(result)
        print("========================================================")
    except Exception as e:
        print(f"[ERROR] Failed to transcribe: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
