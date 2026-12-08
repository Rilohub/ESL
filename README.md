# Sieć binarna (XNOR i popcount): akcelerator w MyHDL

Projekt z ESL. Prosta sieć neuronowa do rozpoznawania cyfr MNIST z wagami i aktywacjami ±1. Mnożenie zastępuje bramka XNOR, a sumowanie liczenie jedynek (popcount). Sieć trenujemy w PyTorch, a następnie liczy ją akcelerator opisany w MyHDL i sprawdzony w symulacji bit po bicie.

**Autorzy:** Wiktor Minor, Michał Gądek

## Sieć i akcelerator

- Sieć: 784 wejścia (piksele ±1) → 32 neurony ukryte → 10 wyjść (cyfry 0–9).
- Jedna jednostka XNOR-popcount przetwarza 32 bity w jednym takcie.
- Sterownik (automat stanów `CZEKA → WARSTWA1 → WARSTWA2 → KONIEC`) liczy warstwy po kolei, słowo po słowie.
- Wagi warstwy 1 i 2 leżą w ROM (810 słów 32-bitowych), progi neuronów w osobnym ROM (32 wartości).
- Bias neuronu zamieniamy na próg `T = ⌈(784 − b) / 2⌉`, więc w sprzęcie wystarczy jedno porównanie `suma ≥ T`.

## Zawartość notebooka

Plik `Siec_binarna_XNOR_popcount.ipynb` jest podzielony na segmenty, które uruchamia się po kolei:

| Segment | Co robi |
|---|---|
| 1 | Instalacja MyHDL, importy, podłączenie Dysku Google |
| 2 | Wczytanie MNIST i binaryzacja pikseli (≥ 128 → +1) |
| 3 | Trening sieci binarnej (Straight-Through Estimator), dokładność i macierz pomyłek |
| 4 | Pakowanie wag w słowa 32-bitowe, progi, zapis `parametry.json` |
| 5 | Model referencyjny XNOR-popcount w Pythonie i sprawdzenie z PyTorch |
| 6 | MyHDL: jednostka XNOR-popcount |
| 7 | MyHDL: akcelerator (pamięci i sterownik) |
| 8 | MyHDL: testbench i symulacja |
| 9 | Jeden obraz w MyHDL kontra referencja, przebiegi takt po takcie |
| 10 | Zgodność MyHDL z referencją na 1000 obrazów, liczba taktów, czasy |
| 11 | Porównanie dokładności: 1 bit, int8, float32 |
| 12 | Pamięć wag dla 1 bit / int8 / float32 i zestawienie wyników |
| 13 | Konwersja do Verilogu (`akcelerator.v`) i szacunek zasobów w Yosys |

## Jak uruchomić

1. Otwórz notebook w Google Colab.
2. Uruchom segmenty po kolei (*Środowisko wykonawcze → Uruchom wszystko*).
3. Przy segmencie 1 zezwól na dostęp do Dysku Google. Pliki trafiają do `MyDrive/Colab Notebooks/`.

Wymagane biblioteki to `torch`, `torchvision` i `matplotlib` (są w Colabie) oraz `myhdl`. Segment 13 doinstalowuje `yowasp-yosys`. Notebook instaluje oba pakiety sam przez `pip`. Nie jest potrzebny GPU.

Symulacja MyHDL jest wolna, dlatego segment 10 domyślnie sprawdza 1000 obrazów. Dla całego zbioru testowego ustaw `N = 10000`.

## Wyniki

| | Wynik |
|---|---|
| Dokładność 1 bit (PyTorch, 10 000 obrazów) | 89,43% |
| Dokładność int8 / float32 | 93,78% / 93,85% |
| Zgodność MyHDL z modelem referencyjnym | 1000 / 1000 obrazów (cyfra, 10 wyników, warstwa ukryta) |
| Takty na obraz | 811 (32 × 25 + 10 + 1) |
| Czas na obraz przy 100 MHz | 8,11 µs |
| Pamięć wag 1 bit / int8 / float32 | 3,1 KB / 24,8 KB / 99,2 KB |
| Zasoby (Yosys, Xilinx 7-series) | 319 LUT, 83 FF, 1 BRAM36, 0 DSP |

Dokładność zależy trochę od losowej inicjalizacji treningu. Zasoby to szacunek z Yosysa, a Vivado może dać nieco inne liczby.

## Pliki

- `Siec_binarna_XNOR_popcount.ipynb`: cały projekt.
- `parametry.json`: spakowane wagi i progi (tworzy go segment 4).
- `akcelerator.v`: Verilog wygenerowany z MyHDL (tworzy go segment 13).
