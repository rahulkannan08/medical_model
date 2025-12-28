"""
VitaLink Signal Simulators
============================
Real-time simulation modules for EMG and WiFi CSI signals.
Designed for testing and demonstration purposes.
"""

import numpy as np
from scipy import signal
from typing import Tuple, List, Optional
import time


# =============================================================================
# Anti-Gravity Decorators
# =============================================================================

def ag_function(func):
    """Anti-Gravity function decorator for preprocessing functions."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start_time
        print(f"[AG] {func.__name__} executed in {elapsed:.4f}s")
        return result
    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper


def ag_visualize(func):
    """Anti-Gravity visualization decorator."""
    def wrapper(*args, **kwargs):
        print(f"[AG-VIZ] Rendering: {func.__name__}")
        return func(*args, **kwargs)
    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper


def ag_reactive(func):
    """Anti-Gravity reactive decorator for live updates."""
    def wrapper(*args, **kwargs):
        print(f"[AG-REACTIVE] Live update: {func.__name__}")
        return func(*args, **kwargs)
    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper


# =============================================================================
# EMG Signal Simulator
# =============================================================================

class EMGSimulator:
    """
    Simulates throat EMG signals for silent speech recognition.
    Generates realistic 2-channel EMG with configurable parameters.
    """
    
    def __init__(self, sampling_rate: int = 1000, channels: int = 2):
        self.sampling_rate = sampling_rate
        self.channels = channels
        self.window_size = 2000  # 2 seconds
        
        # Speech pattern templates (simplified activation patterns)
        self.speech_patterns = {
            "water": {"freq": [25, 50], "amp": [0.8, 0.6], "duration": 0.8},
            "pain": {"freq": [30, 45], "amp": [0.9, 0.7], "duration": 0.5},
            "yes": {"freq": [40, 60], "amp": [0.5, 0.5], "duration": 0.3},
            "no": {"freq": [35, 55], "amp": [0.6, 0.4], "duration": 0.4},
            "nurse": {"freq": [28, 48], "amp": [0.7, 0.65], "duration": 0.7},
            "noise": {"freq": [20, 80], "amp": [0.3, 0.3], "duration": 1.0}
        }
    
    @ag_function
    def generate_baseline_noise(self, duration: float) -> np.ndarray:
        """Generate baseline EMG noise."""
        n_samples = int(duration * self.sampling_rate)
        noise = np.random.randn(self.channels, n_samples) * 0.05
        return noise
    
    @ag_function
    def generate_muscle_activation(self, word: str) -> np.ndarray:
        """Generate EMG signal for a specific word."""
        if word not in self.speech_patterns:
            word = "noise"
        
        pattern = self.speech_patterns[word]
        n_samples = self.window_size
        t = np.linspace(0, n_samples / self.sampling_rate, n_samples)
        
        emg_signal = np.zeros((self.channels, n_samples))
        
        for ch in range(self.channels):
            # Base muscle activation
            activation = np.zeros(n_samples)
            center = n_samples // 2
            width = int(pattern["duration"] * self.sampling_rate / 2)
            
            # Gaussian envelope
            envelope = np.exp(-0.5 * ((np.arange(n_samples) - center) / width) ** 2)
            
            # EMG-like signal (sum of sinusoids + noise)
            for freq in pattern["freq"]:
                freq_var = freq * (1 + 0.1 * np.random.randn())
                activation += np.sin(2 * np.pi * freq_var * t) * pattern["amp"][ch]
            
            # Add motor unit recruitment variability
            motor_units = np.random.randn(n_samples) * 0.2
            
            emg_signal[ch] = (activation + motor_units) * envelope * pattern["amp"][ch]
        
        # Add realistic noise
        emg_signal += self.generate_baseline_noise(n_samples / self.sampling_rate)
        
        return emg_signal
    
    @ag_function
    def simulate_fatigue(self, emg_signal: np.ndarray, fatigue_level: float = 0.3) -> np.ndarray:
        """Simulate muscle fatigue effects on EMG signal."""
        n_samples = emg_signal.shape[1]
        fatigue_factor = np.linspace(1.0, 1.0 - fatigue_level, n_samples)
        
        # Fatigue causes: amplitude reduction, frequency shift
        fatigued = emg_signal * fatigue_factor
        
        # Low-pass filter to simulate frequency shift
        b, a = signal.butter(4, 0.8, btype='low')
        for ch in range(self.channels):
            fatigued[ch] = signal.filtfilt(b, a, fatigued[ch])
        
        return fatigued
    
    @ag_function
    def add_electrode_artifacts(self, emg_signal: np.ndarray, 
                                 artifact_prob: float = 0.1) -> np.ndarray:
        """Add electrode contact artifacts."""
        result = emg_signal.copy()
        n_samples = emg_signal.shape[1]
        
        for ch in range(self.channels):
            if np.random.random() < artifact_prob:
                # Random spike artifact
                artifact_pos = np.random.randint(0, n_samples)
                artifact_width = np.random.randint(10, 50)
                artifact_amp = np.random.uniform(0.5, 2.0) * np.sign(np.random.randn())
                
                start = max(0, artifact_pos - artifact_width // 2)
                end = min(n_samples, artifact_pos + artifact_width // 2)
                result[ch, start:end] += artifact_amp
        
        return result

    def generate_batch(self, n_samples: int, include_noise: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a batch of simulated EMG samples with labels."""
        words = list(self.speech_patterns.keys())
        if not include_noise:
            words = [w for w in words if w != "noise"]
        
        X = np.zeros((n_samples, self.channels, self.window_size))
        y = []
        
        for i in range(n_samples):
            word = np.random.choice(words)
            emg = self.generate_muscle_activation(word)
            
            # Random augmentations
            if np.random.random() < 0.3:
                emg = self.simulate_fatigue(emg, np.random.uniform(0.1, 0.4))
            if np.random.random() < 0.2:
                emg = self.add_electrode_artifacts(emg)
            
            X[i] = emg
            y.append(word)
        
        return X, np.array(y)


# =============================================================================
# WiFi CSI Signal Simulator
# =============================================================================

class WiFiCSISimulator:
    """
    Simulates WiFi Channel State Information (CSI) for breathing and fall detection.
    Models realistic CSI amplitude variations from human activities.
    """
    
    def __init__(self, n_subcarriers: int = 10, time_steps: int = 50):
        self.n_subcarriers = n_subcarriers
        self.time_steps = time_steps
        self.sampling_interval = 0.1  # 100ms per sample
        
        # Activity patterns
        self.activity_patterns = {
            "normal_breathing": {"bpm_range": (12, 18), "amplitude": 0.3},
            "rapid_breathing": {"bpm_range": (20, 30), "amplitude": 0.5},
            "falling": {"bpm_range": (0, 0), "amplitude": 2.0, "fall_duration": 0.5},
            "resting": {"bpm_range": (10, 14), "amplitude": 0.2}
        }
    
    @ag_function
    def generate_breathing_pattern(self, bpm: float, duration: float) -> np.ndarray:
        """Generate CSI pattern for breathing activity."""
        t = np.linspace(0, duration, int(duration / self.sampling_interval))
        breath_freq = bpm / 60.0  # Convert to Hz
        
        # Breathing is quasi-sinusoidal with slight irregularity
        irregularity = 0.1 * np.random.randn(len(t))
        breathing = np.sin(2 * np.pi * breath_freq * t + irregularity)
        
        # Add harmonics for realism
        breathing += 0.2 * np.sin(4 * np.pi * breath_freq * t)
        
        return breathing
    
    @ag_function
    def generate_fall_pattern(self) -> np.ndarray:
        """Generate CSI pattern for a fall event."""
        t = np.linspace(0, self.time_steps * self.sampling_interval, self.time_steps)
        
        # Fall characteristics: sudden large amplitude change
        fall_start = np.random.uniform(0.3, 0.5) * len(t)
        fall_start = int(fall_start)
        
        pattern = np.zeros(len(t))
        
        # Pre-fall (normal activity)
        pattern[:fall_start] = 0.2 * np.sin(2 * np.pi * 0.25 * t[:fall_start])
        
        # Fall event (large sudden change)
        fall_duration = int(0.1 * len(t))
        pattern[fall_start:fall_start + fall_duration] = np.linspace(0, 2.0, fall_duration)
        
        # Post-fall (minimal movement)
        pattern[fall_start + fall_duration:] = 0.1 * np.random.randn(len(t) - fall_start - fall_duration)
        
        return pattern
    
    @ag_function
    def generate_csi_matrix(self, activity: str) -> Tuple[np.ndarray, float]:
        """Generate full CSI matrix for an activity."""
        pattern_info = self.activity_patterns.get(activity, self.activity_patterns["resting"])
        
        csi_matrix = np.zeros((self.time_steps, self.n_subcarriers))
        
        if activity == "falling":
            base_pattern = self.generate_fall_pattern()
            bpm = 0.0
        else:
            bpm = np.random.uniform(*pattern_info["bpm_range"])
            duration = self.time_steps * self.sampling_interval
            base_pattern = self.generate_breathing_pattern(bpm, duration)
            base_pattern = base_pattern[:self.time_steps]  # Ensure correct length
        
        # Apply pattern across subcarriers with phase shifts
        for sc in range(self.n_subcarriers):
            phase_shift = np.random.uniform(0, 0.5)
            amplitude_var = 1.0 + 0.2 * np.random.randn()
            
            csi_matrix[:, sc] = (base_pattern * pattern_info["amplitude"] * amplitude_var + 
                                 phase_shift + np.random.randn(self.time_steps) * 0.05)
        
        # Add multipath effects
        csi_matrix = self._add_multipath_effects(csi_matrix)
        
        return csi_matrix, bpm
    
    def _add_multipath_effects(self, csi_matrix: np.ndarray) -> np.ndarray:
        """Add realistic multipath propagation effects."""
        # Frequency-selective fading across subcarriers
        fading = np.exp(-np.abs(np.random.randn(self.n_subcarriers)) * 0.1)
        csi_matrix = csi_matrix * fading
        
        # Temporal correlation
        for sc in range(self.n_subcarriers):
            csi_matrix[:, sc] = np.convolve(csi_matrix[:, sc], 
                                            np.ones(3) / 3, mode='same')
        
        return csi_matrix
    
    @ag_function
    def add_environmental_noise(self, csi_matrix: np.ndarray, 
                                 noise_level: float = 0.1) -> np.ndarray:
        """Add environmental noise to CSI data."""
        noise = np.random.randn(*csi_matrix.shape) * noise_level
        
        # Add occasional interference bursts
        if np.random.random() < 0.2:
            burst_start = np.random.randint(0, self.time_steps - 5)
            burst_length = np.random.randint(2, 5)
            noise[burst_start:burst_start + burst_length] *= 3.0
        
        return csi_matrix + noise

    def generate_batch(self, n_samples: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate a batch of simulated CSI samples."""
        activities = list(self.activity_patterns.keys())
        
        X = np.zeros((n_samples, self.time_steps, self.n_subcarriers))
        y_class = []
        y_bpm = np.zeros(n_samples)
        
        for i in range(n_samples):
            activity = np.random.choice(activities)
            csi, bpm = self.generate_csi_matrix(activity)
            csi = self.add_environmental_noise(csi, np.random.uniform(0.05, 0.15))
            
            X[i] = csi
            y_class.append(activity)
            y_bpm[i] = bpm
        
        return X, np.array(y_class), y_bpm


# =============================================================================
# Interactive Widgets (Anti-Gravity Reactive)
# =============================================================================

class VitaLinkWidgets:
    """Interactive widgets for VitaLink data exploration."""
    
    def __init__(self):
        self.emg_sim = EMGSimulator()
        self.csi_sim = WiFiCSISimulator()
    
    @ag_reactive
    def emg_signal_viewer(self, word: str = "water", add_noise: bool = True, 
                          fatigue_level: float = 0.0):
        """Interactive EMG signal viewer."""
        emg = self.emg_sim.generate_muscle_activation(word)
        
        if fatigue_level > 0:
            emg = self.emg_sim.simulate_fatigue(emg, fatigue_level)
        
        if add_noise:
            emg = self.emg_sim.add_electrode_artifacts(emg, artifact_prob=0.3)
        
        return {
            "signal": emg,
            "word": word,
            "channels": self.emg_sim.channels,
            "samples": self.emg_sim.window_size,
            "sampling_rate": self.emg_sim.sampling_rate
        }
    
    @ag_reactive
    def csi_breathing_viewer(self, activity: str = "normal_breathing"):
        """Interactive CSI breathing waveform viewer."""
        csi, bpm = self.csi_sim.generate_csi_matrix(activity)
        
        return {
            "csi_matrix": csi,
            "activity": activity,
            "bpm": bpm,
            "time_steps": self.csi_sim.time_steps,
            "subcarriers": self.csi_sim.n_subcarriers
        }
    
    @ag_reactive
    def dataset_size_estimator(self, n_emg_samples: int = 1000, 
                                n_csi_samples: int = 1000) -> dict:
        """Estimate dataset size and memory footprint."""
        # EMG: (n_samples, 2, 2000) float32
        emg_size_bytes = n_emg_samples * 2 * 2000 * 4
        
        # CSI: (n_samples, 50, 10) float32
        csi_size_bytes = n_csi_samples * 50 * 10 * 4
        
        return {
            "emg_samples": n_emg_samples,
            "csi_samples": n_csi_samples,
            "emg_size_mb": emg_size_bytes / (1024 * 1024),
            "csi_size_mb": csi_size_bytes / (1024 * 1024),
            "total_size_mb": (emg_size_bytes + csi_size_bytes) / (1024 * 1024)
        }
    
    @ag_reactive
    def esp32_ram_preview(self, model_type: str = "combined") -> dict:
        """Preview ESP32 RAM usage (static estimate)."""
        ram_budget = {
            "emg_only": {
                "model": 50,
                "input_buffer": 16,  # 2 * 2000 * 4 bytes
                "output_buffer": 1,
                "system": 100,
                "available": 320
            },
            "csi_only": {
                "model": 75,
                "input_buffer": 8,  # 50 * 10 * 4 bytes
                "output_buffer": 2,
                "system": 100,
                "available": 320
            },
            "combined": {
                "model": 125,
                "input_buffer": 24,
                "output_buffer": 3,
                "system": 100,
                "available": 320
            }
        }
        
        budget = ram_budget.get(model_type, ram_budget["combined"])
        used = budget["model"] + budget["input_buffer"] + budget["output_buffer"] + budget["system"]
        
        return {
            "model_type": model_type,
            "ram_breakdown_kb": budget,
            "total_used_kb": used,
            "remaining_kb": budget["available"] - used,
            "utilization_percent": (used / budget["available"]) * 100
        }


# =============================================================================
# Utility Functions
# =============================================================================

@ag_function
def calculate_memory_requirements(X: np.ndarray, dtype: str = "float32") -> dict:
    """Calculate memory requirements for a numpy array."""
    dtype_sizes = {"float32": 4, "float16": 2, "int8": 1, "int16": 2}
    element_size = dtype_sizes.get(dtype, 4)
    
    total_elements = np.prod(X.shape)
    size_bytes = total_elements * element_size
    
    return {
        "shape": X.shape,
        "dtype": dtype,
        "elements": int(total_elements),
        "size_bytes": int(size_bytes),
        "size_kb": size_bytes / 1024,
        "size_mb": size_bytes / (1024 * 1024)
    }


@ag_function
def validate_esp32_compatibility(model_size_kb: float, 
                                  input_size_kb: float,
                                  batch_size: int = 1) -> dict:
    """Validate if model is compatible with ESP32 constraints."""
    ESP32_RAM_KB = 320
    ESP32_FLASH_KB = 4096
    SYSTEM_OVERHEAD_KB = 100
    
    runtime_ram = model_size_kb + (input_size_kb * batch_size) + SYSTEM_OVERHEAD_KB
    
    return {
        "model_size_kb": model_size_kb,
        "input_size_kb": input_size_kb,
        "batch_size": batch_size,
        "runtime_ram_kb": runtime_ram,
        "ram_available_kb": ESP32_RAM_KB,
        "ram_compatible": runtime_ram < ESP32_RAM_KB,
        "flash_compatible": model_size_kb < ESP32_FLASH_KB,
        "recommendation": "Compatible" if runtime_ram < ESP32_RAM_KB else "Reduce model size or use quantization"
    }


if __name__ == "__main__":
    print("VitaLink Signal Simulators")
    print("=" * 40)
    
    # Test EMG Simulator
    emg_sim = EMGSimulator()
    X_emg, y_emg = emg_sim.generate_batch(10)
    print(f"EMG batch shape: {X_emg.shape}")
    print(f"EMG labels: {np.unique(y_emg)}")
    
    # Test WiFi CSI Simulator
    csi_sim = WiFiCSISimulator()
    X_csi, y_class, y_bpm = csi_sim.generate_batch(10)
    print(f"CSI batch shape: {X_csi.shape}")
    print(f"CSI labels: {np.unique(y_class)}")
    print(f"BPM range: {y_bpm.min():.1f} - {y_bpm.max():.1f}")
    
    # Test widgets
    widgets = VitaLinkWidgets()
    
    ram_info = widgets.esp32_ram_preview("combined")
    print(f"\nESP32 RAM Preview (combined):")
    print(f"  Used: {ram_info['total_used_kb']}KB / {ram_info['remaining_kb'] + ram_info['total_used_kb']}KB")
    print(f"  Utilization: {ram_info['utilization_percent']:.1f}%")
