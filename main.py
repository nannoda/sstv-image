import numpy as np;
import matplotlib.pyplot as plt;
from scipy.io import wavfile;
from PIL import Image;
import os;

SAMPLE_RATE = 44100;
FREQ_MIN = 1500.0;
FREQ_MAX = 2300.0;
FREQ_SYNC = 1200.0;

DURATION_SYNC = 0.01;
DURATION_PIXEL = 0.001;

IMG_WIDTH = 200;
IMG_HEIGHT = 100;

def buat_gambar_tes(filename="test_input.png"):
    """Membuat Gambar gradasi hitam ke putih"""
    print(f"Membuat Gambar {filename}");
    img = Image.new("L", (IMG_WIDTH, IMG_HEIGHT));  
    pixels = img.load();
    
    for i in range(IMG_HEIGHT):
        for j in range(IMG_WIDTH):
            pixels_value = int((j / (IMG_WIDTH-1))*255);
            pixels[j,i] = pixels_value;
    
    img.save(filename);
    print("Gambar berhasil dibuat");
    
def encode_gambar_to_audio(input_png, output_wave):
    """Membaca file gambar"""
    print(f"\nEncode {input_png} ke {output_wave}");
    
    try:
        img = Image.open(input_png);
    except FileNotFoundError:
        print(f"Error : File {input_png} tidak ditemukan");
        return;
    
    img = img.resize((IMG_WIDTH, IMG_HEIGHT));
    img = img.convert("L");
    pixels = img.load();
    
    audio_data = np.array([]);
    
    for i in range(IMG_HEIGHT):
        print(f"Memproses baris {i+1}/{IMG_HEIGHT}");
        
        t_sync = np.linspace(0, DURATION_SYNC, int(SAMPLE_RATE*DURATION_SYNC), endpoint=False);
        wave_sync = 0.5*np.sin(2*np.pi*FREQ_SYNC*t_sync);
        audio_data = np.concatenate((audio_data, wave_sync));
    
        for j in range(IMG_WIDTH):
            pixel_value = pixels[j,i];
            pixel_normalized = pixel_value / 255.0;
            freq = FREQ_MIN + (FREQ_MAX-FREQ_MIN)*pixel_normalized;
            
            t_pixel = np.linspace(0, DURATION_PIXEL, int(SAMPLE_RATE*DURATION_PIXEL), endpoint=False);
            wave_pixel = 0.5*np.sin(2*np.pi*freq*t_pixel);
            
            audio_data = np.concatenate((audio_data, wave_pixel));
        
    print("\nMenyimpan file audio");
    audio_int = np.int16(audio_data/np.max(np.abs(audio_data))*32767);
    wavfile.write(output_wave, SAMPLE_RATE, audio_int);
    print(f"File audio berhasil disimpan sebagai {output_wave}");

    return True;

def plot_audio(filename):
    """Membaca file audio"""
    print(f"\nMembaca file audio untuk di-plot: {filename}...")
    try:
        sample_rate, audio_data = wavfile.read(filename)
    except FileNotFoundError:
        print(f"Error: File {filename} tidak ditemukan.")
        return

    # Normalisasi audio
    if audio_data.dtype == np.int16:
        audio_data = audio_data.astype(float) / 32767.0

    duration = len(audio_data) / sample_rate
    time_axis = np.linspace(0., duration, len(audio_data))

    print(f"Sample Rate: {sample_rate} Hz")
    print(f"Durasi Audio: {duration:.2f} detik")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot 1: Waveform
    print("Membuat plot Waveform...")
    ax1.plot(time_axis, audio_data)
    ax1.set_title("Audio Waveform (Bentuk Gelombang)")
    ax1.set_xlabel("Waktu (detik)")
    ax1.set_ylabel("Amplitudo")
    ax1.grid(True)

    # Plot 2: Spectrogram
    print("Membuat plot Spectrogram...")
    ax2.specgram(audio_data, NFFT=256, Fs=sample_rate, noverlap=128, cmap='viridis')
    ax2.set_title("Spectrogram (Frekuensi vs. Waktu)")
    ax2.set_xlabel("Waktu (detik)")
    ax2.set_ylabel("Frekuensi (Hz)")
    ax2.set_ylim(0, 3000) # Fokus pada frekuensi yang relevan

    plt.tight_layout()
    print("Menampilkan grafik...")
    plt.show()

def main():
    gambar_input = "kucing.png";
    gambar_input2 = "sawah.jpeg"
    audio_output = "test_output.wav";
    audio_output2 = "test_output2.wav";
    
    if os.path.exists(gambar_input):
        os.remove(gambar_input);
    if os.path.exists(audio_output):
        os.remove(audio_output);
        
    if os.path.exists(gambar_input2):
        os.remove(gambar_input2);
    if os.path.exists(audio_output2):
        os.remove(audio_output2);
        
    buat_gambar_tes(gambar_input);
    buat_gambar_tes(gambar_input2);
    success = encode_gambar_to_audio(gambar_input, audio_output);
    
    if success:
        plot_audio(audio_output);
    else:
        print("Encode Gagal");
    
if __name__ == "__main__":
    main();