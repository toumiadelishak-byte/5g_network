"""Simulation OFDM basique pour 5G NR."""
import numpy as np
import matplotlib.pyplot as plt

class OFDMSimulator:
    def __init__(self, N_subcarriers=64, cp_len=16, modulation='QAM16'):
        self.N  = N_subcarriers
        self.cp = cp_len
        self.modulation = modulation

    def generate_bits(self, n_bits: int) -> np.ndarray:
        return np.random.randint(0, 2, n_bits)

    def qam_modulate(self, bits: np.ndarray, M: int = 16) -> np.ndarray:
        """M-QAM modulation simplifiée."""
        bits_per_sym = int(np.log2(M))
        symbols = []
        for i in range(0, len(bits) - bits_per_sym + 1, bits_per_sym):
            group = bits[i:i+bits_per_sym]
            idx   = int(''.join(map(str, group)), 2)
            side  = int(np.sqrt(M))
            I = (2*(idx % side) - side + 1)
            Q = (2*(idx // side) - side + 1)
            symbols.append(complex(I, Q))
        return np.array(symbols, dtype=complex)

    def ifft_block(self, symbols: np.ndarray) -> np.ndarray:
        """IDFT (IFFT sur N sous-porteuses)."""
        mapped = np.zeros(self.N, dtype=complex)
        mapped[:len(symbols)] = symbols
        return np.fft.ifft(mapped) * np.sqrt(self.N)

    def add_cp(self, block: np.ndarray) -> np.ndarray:
        return np.concatenate([block[-self.cp:], block])

    def remove_cp(self, block: np.ndarray) -> np.ndarray:
        return block[self.cp:]

    def awgn_channel(self, signal: np.ndarray, snr_db: float) -> np.ndarray:
        snr     = 10 ** (snr_db / 10)
        noise   = (np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape)) / np.sqrt(2*snr)
        return signal + noise

    def simulate(self, n_symbols=10, snr_db=20.0):
        bits     = self.generate_bits(n_symbols * 4)
        symbols  = self.qam_modulate(bits, M=16)[:self.N]
        tx_block = self.add_cp(self.ifft_block(symbols))

        rx_noisy = self.awgn_channel(tx_block, snr_db)
        rx_block = np.fft.fft(self.remove_cp(rx_noisy)) / np.sqrt(self.N)

        # Constellation
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.scatter(symbols.real, symbols.imag, c='blue', s=50, label='Tx')
        ax1.scatter(rx_block.real, rx_block.imag, c='red', s=20, alpha=.6, label='Rx')
        ax1.set_title(f"Constellation QAM-16 (SNR={snr_db} dB)"); ax1.legend(); ax1.grid(True)

        ax2.plot(np.abs(tx_block), label='Signal TX (+ CP)')
        ax2.plot(np.abs(rx_noisy), label='Signal RX (bruité)', alpha=.7)
        ax2.set_title("Signal OFDM dans le temps"); ax2.legend(); ax2.grid(True)
        plt.tight_layout(); plt.show()

if __name__ == '__main__':
    sim = OFDMSimulator(N_subcarriers=64, cp_len=16)
    sim.simulate(snr_db=20.0)
    sim.simulate(snr_db=5.0)
