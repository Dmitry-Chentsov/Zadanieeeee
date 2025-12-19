import math
import numpy as np
import xml.etree.ElementTree as ET
from xml.dom import minidom
import matplotlib.pyplot as plt
from scipy.special import spherical_jn, spherical_yn

C_LIGHT = 299_792_458.0  #скорость света

class MieSphereRCS:
    #Расчёт ЭПР идеально проводящей сферы
    def __init__(self, diameter_m: float):
        self.d = diameter_m
        self.r = diameter_m / 2.0

    @staticmethod
    def _nmax(x: float) -> int:
        return max(1, int(math.floor(x + 4.0 * (x**(1.0/3.0)) + 2.0)))

    def rcs_at_frequency(self, f_hz: float) -> float:
        lam = C_LIGHT / f_hz
        k = 2.0 * math.pi / lam
        x = k * self.r
        nmax = self._nmax(x)

        s = 0.0 + 0.0j
        for n in range(1, nmax + 1):
            jn = spherical_jn(n, x)
            yn = spherical_yn(n, x)
            hn = jn + 1j * yn

            jn_1 = spherical_jn(n - 1, x)
            yn_1 = spherical_yn(n - 1, x)
            hn_1 = jn_1 + 1j * yn_1

            a_n = jn / hn
            b_n = (x * jn_1 - n * jn) / (x * hn_1 - n * hn)

            s += ((-1)**n) * (n + 0.5) * (b_n - a_n)

        sigma = (lam**2 / math.pi) * (abs(s)**2)
        return sigma

    def rcs_sweep(self, fmin_hz: float, fmax_hz: float, points: int = 500):
        freqs = np.linspace(fmin_hz, fmax_hz, points)
        lambdas = C_LIGHT / freqs
        rcs = np.array([self.rcs_at_frequency(f) for f in freqs])
        return freqs, lambdas, rcs


class RCSResultWriter:
    #Запись результатов в XML по заданному шаблону.
    def __init__(self, filename: str):
        self.filename = filename

    def write(self, freqs, lambdas, rcs):
        root = ET.Element("data")

        freq_node = ET.SubElement(root, "frequencydata")
        for f in freqs:
            ET.SubElement(freq_node, "f").text = f"{f:.6f}"

        lam_node = ET.SubElement(root, "lambdadata")
        for lam in lambdas:
            ET.SubElement(lam_node, "lambda").text = f"{lam:.9f}"

        rcs_node = ET.SubElement(root, "rcsdata")
        for s in rcs:
            ET.SubElement(rcs_node, "rcs").text = f"{s:.9e}"

        xml_str = ET.tostring(root, encoding="utf-8")
        parsed = minidom.parseString(xml_str)
        pretty_xml = parsed.toprettyxml(indent="    ", encoding="UTF-8")

        header = b'<?xml version="1.1" encoding="UTF-8" ?>\n'
        with open(self.filename, "wb") as f:
            f.write(header)
            for line in pretty_xml.splitlines():
                if not line.strip().startswith(b'<?xml'):
                    f.write(line + b"\n")


def main():
    #Dариант 20
    D = 0.350      # м
    fmin = 0.01e9  # 10 МГц
    fmax = 4e9     # 4 ГГц

    solver = MieSphereRCS(diameter_m=D)
    freqs, lambdas, rcs = solver.rcs_sweep(fmin, fmax, points=1000)

    writer = RCSResultWriter("rcs_v20.xml")
    writer.write(freqs, lambdas, rcs)
    print("XML сохранён: rcs_v20.xml")

    # Построение графика
    plt.figure(figsize=(8,5))
    plt.plot(freqs, rcs, lw=1.5)
    plt.xlabel("Частота, Гц")
    plt.ylabel("ЭПР, м²")
    plt.title(f"ЭПР идеально проводящей сферы (D={D} м)")
    plt.grid(True, which="both", ls=":")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()