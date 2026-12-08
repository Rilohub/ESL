import myhdl # !pip install -q myhdl. Jeśli masz to w osobnej komórce, to wszystko gra.
import json
import math
import time
import random
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.datasets import MNIST
from torch.utils.data import DataLoader, TensorDataset
from myhdl import block, always, always_comb, instance, Signal, intbv, enum, delay, StopSimulation

from google.colab import drive

drive.mount("/content/drive")
folder = "/content/drive/MyDrive/Colab Notebooks/"
os.makedirs(folder, exist_ok=True)
os.chdir(folder)

print("Folder projektu:", os.getcwd())
torch.manual_seed(42)
random.seed(42)

trening = MNIST("data", train=True, download=True)
test = MNIST("data", train=False, download=True)

# Binaryzacja wejścia
x_train = (trening.data.reshape(-1, 784) >= 128).float() * 2 - 1
x_test = (test.data.reshape(-1, 784) >= 128).float() * 2 - 1

y_train = trening.targets
y_test = test.targets

dane = DataLoader(TensorDataset(x_train, y_train), batch_size=256, shuffle=True)
print("Obrazy treningowe:", len(x_train), "| testowe:", len(x_test))

def binarnie(x):
    znaki = torch.where(x >= 0, 1.0, -1.0)
    ograniczone = torch.clamp(x, -1, 1)

    return znaki + (ograniczone - ograniczone.detach())


class SiecBinarna(nn.Module):
    def __init__(self):
        super().__init__()

        # tworzenie warstw
        self.warstwa1 = nn.Linear(784, 32)
        self.warstwa2 = nn.Linear(32, 10, bias=False)

        # Wagi losujemy, biasy zerujemy
        nn.init.normal_(self.warstwa1.weight, mean=0, std=0.1)
        nn.init.zeros_(self.warstwa1.bias)
        nn.init.normal_(self.warstwa2.weight, mean=0, std=0.1)

    def forward(self, x):
        # Pierwsza warstwa z binarnymi wagami
        suma = F.linear(x, binarnie(self.warstwa1.weight), 28 * self.warstwa1.bias)
        ukryta = binarnie(suma / 28)
        wyniki = F.linear(ukryta, binarnie(self.warstwa2.weight))

        return wyniki


def trenuj(model, dane, epoki=30, learning_rate=0.001):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    funkcja_straty = nn.CrossEntropyLoss()
    model.train()

    for epoka in range(epoki):
        suma_strat = 0
        liczba_obrazow = 0

        for obrazy, etykiety in dane:
            optimizer.zero_grad()

            wyniki = model(obrazy)
            strata = funkcja_straty(wyniki / 4, etykiety)

            strata.backward()
            optimizer.step()

            with torch.no_grad():
                model.warstwa1.weight.clamp_(-1, 1)
                model.warstwa2.weight.clamp_(-1, 1)

            suma_strat += strata.item() * len(obrazy)
            liczba_obrazow += len(obrazy)

        print("Epoka:", epoka + 1, "Strata:", round(suma_strat / liczba_obrazow, 4))

    model.eval()


model = SiecBinarna()
trenuj(model, dane, epoki=30, learning_rate=0.001)


# Wiersz = prawdziwa cyfra, kolumna = rozpoznana cyfra
macierz = torch.zeros(10, 10, dtype=torch.int64)

with torch.no_grad():
    przewidywania = model(x_test).argmax(dim=1)

for prawdziwa, rozpoznana in zip(y_test.tolist(), przewidywania.tolist()):
    macierz[prawdziwa, rozpoznana] += 1

dokl_1bit = 100 * (przewidywania == y_test).float().mean().item()
print("Dokładność sieci binarnej:", round(dokl_1bit, 2), "%")

dokladnosci = [100 * macierz[c, c].item() / macierz[c].sum().item() for c in range(10)]

fig, ax = plt.subplots(1, 2, figsize=(12, 4))

ax[0].bar(range(10), dokladnosci, color="steelblue")
ax[0].set_xticks(range(10))
ax[0].set_ylim(0, 100)
ax[0].set_xlabel("Prawdziwa cyfra")
ax[0].set_ylabel("Poprawnie rozpoznane [%]")
ax[0].set_title("Dokładność dla każdej cyfry")

obraz = ax[1].imshow(macierz.numpy(), cmap="Blues")
ax[1].set_xticks(range(10))
ax[1].set_yticks(range(10))
ax[1].set_xlabel("Rozpoznana cyfra")
ax[1].set_ylabel("Prawdziwa cyfra")
ax[1].set_title("Macierz pomyłek")
fig.colorbar(obraz, ax=ax[1], label="Liczba obrazów")

plt.tight_layout()
plt.show()

def pakuj(wartosci):
    slowa = []

    for poczatek in range(0, len(wartosci), 32):
        slowo = 0

        for bit in range(32):
            indeks = poczatek + bit

            if indeks < len(wartosci):
                if wartosci[indeks] > 0:
                    slowo = slowo | (1 << bit)

        slowa.append(slowo)

    return slowa


with torch.no_grad():
    wagi1 = binarnie(model.warstwa1.weight).tolist()
    wagi2 = binarnie(model.warstwa2.weight).tolist()
    biasy = (28 * model.warstwa1.bias).tolist()

W1 = []
W2 = []
progi = []

for neuron in range(32):
    W1.append(pakuj(wagi1[neuron]))

    # Próg: ceil((784 - bias) / 2)
    prog = math.ceil((784 - biasy[neuron]) / 2)

    # 0 oznacza stale +1, a 785 oznacza stale -1
    prog = max(0, min(785, prog))
    progi.append(prog)

for neuron in range(10):
    W2.append(pakuj(wagi2[neuron])[0])

parametry = {"W1": W1, "W2": W2, "progi": progi}

with open("parametry.json", "w") as plik:
    json.dump(parametry, plik, indent=2)

print("Zapisano parametry.json")
print("W1:", len(W1), "neuronów po", len(W1[0]), "słów | W2:", len(W2), "słów | progi:", progi[:6], "...")

def referencja(slowa, parametry):
    wyjscie1 = []

    # Pierwsza warstwa: 32 neurony
    for neuron in range(32):
        licznik = 0

        for k in range(25):
            # 784 = 24*32 + 16, maska na ostatnie słowo bo nie ma 32 bitów
            if k == 24:
                maska = 0xFFFF
            else:
                maska = 0xFFFFFFFF

            waga = parametry["W1"][neuron][k]
            xnor = (~(slowa[k] ^ waga)) & maska
            licznik += bin(xnor).count("1")

        if licznik >= parametry["progi"][neuron]:
            wyjscie1.append(1)
        else:
            wyjscie1.append(-1)

    slowo_ukryte = pakuj(wyjscie1)[0]
    wyniki = []

    # Druga warstwa: 10 neuronów
    for neuron in range(10):
        waga = parametry["W2"][neuron]
        xnor = (~(slowo_ukryte ^ waga)) & 0xFFFFFFFF
        licznik = bin(xnor).count("1")

        wyniki.append(2 * licznik - 32)

    # Przy remisie wybieramy mniejszą cyfrę
    cyfra = wyniki.index(max(wyniki))

    return cyfra, wyniki, slowo_ukryte

with torch.no_grad():
    wyniki_sieci = model(x_test[:100]).tolist()

for i in range(100):
    slowa = pakuj(x_test[i].tolist())
    cyfra, wyniki_ref, _ = referencja(slowa, parametry)

    assert wyniki_ref == wyniki_sieci[i], "Różnica dla obrazu " + str(i)

print("Referencja zgodna z siecią PyTorch dla 100 obrazów")

@block
def xnor_popcount(x, w, maska, wynik):
    zgodne = Signal(intbv(0)[32:])

    @always_comb
    def xnor():
        zgodne.next = ~(x ^ w) & maska

    @always_comb
    def popcount():
        suma = intbv(0, min=0, max=33)
        for i in range(32):
            if zgodne[i]:
                suma[:] = suma + 1
        wynik.next = suma

    return xnor, popcount

# Zawartość pamięci ROM z wyeksportowanych parametrów
WAGI = []
for neuron in range(32):
    WAGI += parametry["W1"][neuron]
WAGI += parametry["W2"]
WAGI = tuple(WAGI)
PROGI = tuple(parametry["progi"])


@block
def akcelerator(clk, start, we, waddr, wdata, gotowe, cyfra):
    Stan = enum('CZEKA', 'WARSTWA1', 'WARSTWA2', 'KONIEC')
    stan = Signal(Stan.CZEKA)

    # Pamięć obrazu, warstwa ukryta i wyniki warstwy 2
    obraz = [Signal(intbv(0)[32:]) for _ in range(25)]
    ukryta = Signal(intbv(0)[32:])
    wyniki = [Signal(intbv(0, min=-32, max=33)) for _ in range(10)]

    # Liczniki sterownika
    neuron = Signal(intbv(0, min=0, max=32))
    slowo = Signal(intbv(0, min=0, max=25))
    adres = Signal(intbv(0, min=0, max=810))
    akumulator = Signal(intbv(0, min=0, max=785))
    najlepszy = Signal(intbv(0, min=0, max=33))

    # Wejścia i wyjście jednostki XNOR-popcount
    waga = Signal(intbv(0)[32:])
    prog = Signal(intbv(0, min=0, max=786))
    x = Signal(intbv(0)[32:])
    maska = Signal(intbv(0)[32:])
    pc = Signal(intbv(0, min=0, max=33))

    jednostka = xnor_popcount(x, waga, maska, pc)

    @always_comb
    def pamiec_wag():
        waga.next = WAGI[int(adres)]

    @always_comb
    def pamiec_progow():
        prog.next = PROGI[int(neuron)]

    @always_comb
    def wejscie():
        # Warstwa 1 czyta słowo obrazu, warstwa 2 słowo warstwy ukrytej
        if stan == Stan.WARSTWA2:
            x.next = ukryta
            maska.next = 0xFFFFFFFF
        else:
            x.next = obraz[int(slowo)]
            if slowo == 24:
                maska.next = 0xFFFF
            else:
                maska.next = 0xFFFFFFFF

    @always(clk.posedge)
    def zapis_obrazu():
        if we:
            obraz[int(waddr)].next = wdata

    @always(clk.posedge)
    def sterownik():
        gotowe.next = 0

        if stan == Stan.CZEKA:
            if start:
                neuron.next = 0
                slowo.next = 0
                adres.next = 0
                akumulator.next = 0
                stan.next = Stan.WARSTWA1

        elif stan == Stan.WARSTWA1:
            suma = intbv(0, min=0, max=785)
            suma[:] = akumulator + pc
            adres.next = adres + 1

            if slowo == 24:
                # ostatnie słowo neuronu: porównanie z progiem
                ukryta.next[int(neuron)] = suma >= prog
                akumulator.next = 0
                slowo.next = 0
                if neuron == 31:
                    neuron.next = 0
                    stan.next = Stan.WARSTWA2
                else:
                    neuron.next = neuron + 1
            else:
                akumulator.next = suma
                slowo.next = slowo + 1

        elif stan == Stan.WARSTWA2:
            wyniki[int(neuron)].next = 2 * pc - 32
            # ściśle większy: przy remisie zostaje mniejsza cyfra
            if neuron == 0 or pc > najlepszy:
                najlepszy.next = pc
                cyfra.next = neuron
            if neuron == 9:
                adres.next = 0
                neuron.next = 0
                stan.next = Stan.KONIEC
            else:
                adres.next = adres + 1
                neuron.next = neuron + 1

        elif stan == Stan.KONIEC:
            gotowe.next = 1
            stan.next = Stan.CZEKA

    return jednostka, pamiec_wag, pamiec_progow, wejscie, zapis_obrazu, sterownik

def symuluj(obrazy, slad=False):
    clk = Signal(bool(0))
    start = Signal(bool(0))
    we = Signal(bool(0))
    waddr = Signal(intbv(0, min=0, max=25))
    wdata = Signal(intbv(0)[32:])
    gotowe = Signal(bool(0))
    cyfra = Signal(intbv(0, min=0, max=10))

    wyniki = []
    przebieg = []

    @block
    def testbench():
        dut = akcelerator(clk, start, we, waddr, wdata, gotowe, cyfra)
        wnetrze = dut.symdict

        @always(delay(5))
        def zegar():
            clk.next = not clk

        @instance
        def bodziec():
            for obraz in obrazy:
                # zapis obrazu do pamięci
                slowa = pakuj(obraz)
                for k in range(25):
                    we.next = 1
                    waddr.next = k
                    wdata.next = slowa[k]
                    yield clk.negedge
                we.next = 0

                # start i czekanie na wynik
                start.next = 1
                yield clk.negedge
                start.next = 0

                takty = 0
                while not gotowe:
                    yield clk.posedge
                    yield delay(1)
                    takty += 1

                    if slad and len(wyniki) == 0:
                        stan = str(wnetrze["stan"].val)
                        if stan == "WARSTWA1":
                            suma = int(wnetrze["akumulator"]) + int(wnetrze["pc"])
                        else:
                            suma = 0
                        przebieg.append({
                            "stan": stan,
                            "neuron": int(wnetrze["neuron"]),
                            "suma": suma,
                            "koniec_neuronu": stan == "WARSTWA1" and int(wnetrze["slowo"]) == 24,
                        })

                wyniki.append({
                    "cyfra": int(cyfra),
                    "wyniki": [int(w) for w in wnetrze["wyniki"]],
                    "ukryta": int(wnetrze["ukryta"]),
                    "takty": takty,
                })
            raise StopSimulation

        return dut, zegar, bodziec

    testbench().run_sim(quiet=1)
    return wyniki, przebieg


i = random.randint(0, 9999)
obraz_i = x_test[i].tolist()

sprzet, przebieg = symuluj([obraz_i], slad=True)
sprzet = sprzet[0]
cyfra_ref, wyniki_ref, ukryta_ref = referencja(pakuj(obraz_i), parametry)

print("Prawdziwa cyfra:", y_test[i].item())
print("MyHDL:      ", sprzet["cyfra"], sprzet["wyniki"])
print("Referencja: ", cyfra_ref, wyniki_ref)
print("Warstwa ukryta zgodna:", sprzet["ukryta"] == ukryta_ref)
print("Takty na obraz:", sprzet["takty"])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 2]})

ax[0].imshow(x_test[i].reshape(28, 28), cmap="gray", vmin=-1, vmax=1)
ax[0].set_title("Wejście, cyfra " + str(y_test[i].item()))
ax[0].axis("off")

# Wyniki 10 neuronów obok siebie
cyfry = list(range(10))
ax[1].bar([c - 0.2 for c in cyfry], sprzet["wyniki"], width=0.4, label="MyHDL", color="steelblue")
ax[1].bar([c + 0.2 for c in cyfry], wyniki_ref, width=0.4, label="Referencja", color="orange")
ax[1].axhline(0, color="black", linewidth=0.8)
ax[1].set_xticks(cyfry)
ax[1].set_xlabel("Cyfra")
ax[1].set_ylabel("2*C - 32")
ax[1].set_title("Warstwa wyjściowa: rozpoznano " + str(sprzet["cyfra"]))
ax[1].legend()

plt.tight_layout()
plt.show()

suma = [p["suma"] for p in przebieg]
nazwy_stanow = ["CZEKA", "WARSTWA1", "WARSTWA2", "KONIEC"]
stany = [nazwy_stanow.index(p["stan"]) for p in przebieg]
takty = list(range(1, len(przebieg) + 1))

fig, ax = plt.subplots(3, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [2, 1, 2]})

ax[0].plot(takty, suma, color="steelblue", linewidth=0.8)
ax[0].set_ylabel("Zgodne bity")
ax[0].set_title("Przetwarzanie jednego obrazu (" + str(len(przebieg)) + " taktów)")

ax[1].step(takty, stany, where="post", color="darkred")
ax[1].set_yticks(range(len(nazwy_stanow)))
ax[1].set_yticklabels(nazwy_stanow)
ax[1].set_xlabel("Takt zegara")

# Zbliżenie: 6 pierwszych neuronów i ich progi
konce = [t for t, p in zip(takty, przebieg) if p["koniec_neuronu"]]
zakres = konce[5] + 2
ax[2].plot(takty[:zakres], suma[:zakres], marker=".", color="steelblue", label="suma zgodnych bitów")
for n in range(6):
    t_konca = konce[n]
    wynik = suma[t_konca - 1]
    ax[2].hlines(PROGI[n], t_konca - 24, t_konca, colors="orange", linestyles="dashed",
                 label="próg T" if n == 0 else None)
    if wynik >= PROGI[n]:
        ax[2].plot(t_konca, wynik, "o", markersize=9, color="seagreen")
    else:
        ax[2].plot(t_konca, wynik, "o", markersize=9, color="crimson")
ax[2].set_ylim(0, max(suma[:zakres]) + 50)
ax[2].set_xlabel("Takt zegara")
ax[2].set_ylabel("Zgodne bity")
ax[2].set_title("Zbliżenie: zielony = suma ≥ T (wyjście +1), czerwony = wyjście −1")
ax[2].legend(loc="lower right")

plt.tight_layout()
plt.show()

N = 1000

obrazy = [x_test[i].tolist() for i in range(N)]

poczatek = time.time()
sprzet_lista, _ = symuluj(obrazy)
czas_myhdl = (time.time() - poczatek) / N

poczatek = time.time()
referencje = [referencja(pakuj(obraz), parametry) for obraz in obrazy]
czas_python = (time.time() - poczatek) / N

zgodne = 0
poprawne = 0
for i in range(N):
    s = sprzet_lista[i]
    if (s["cyfra"], s["wyniki"], s["ukryta"]) == referencje[i]:
        zgodne += 1
    if s["cyfra"] == y_test[i].item():
        poprawne += 1

dokl_myhdl = 100 * poprawne / N
takty_obraz = sprzet_lista[0]["takty"]

print("Obrazy w pełni zgodne z referencją:", zgodne, "/", N)
print("Dokładność akceleratora na", N, "obrazach:", round(dokl_myhdl, 2), "%")
print("Takty na obraz:", takty_obraz)

class SiecFloat(nn.Module):
    def __init__(self):
        super().__init__()
        self.warstwa1 = nn.Linear(784, 32)
        self.warstwa2 = nn.Linear(32, 10)

    def forward(self, x):
        return self.warstwa2(F.relu(self.warstwa1(x)))


siec_float = SiecFloat()
optimizer = torch.optim.Adam(siec_float.parameters(), lr=0.001)

for epoka in range(10):
    for obrazy_b, etykiety in dane:
        optimizer.zero_grad()
        strata = F.cross_entropy(siec_float(obrazy_b), etykiety)
        strata.backward()
        optimizer.step()

siec_float.eval()
with torch.no_grad():
    dokl_float = 100 * (siec_float(x_test).argmax(1) == y_test).float().mean().item()
print("Dokładność float32:", round(dokl_float, 2), "%")

def kwantyzuj(t):
    # symetryczna kwantyzacja int8: wartość = skala * liczba całkowita z [-127, 127]
    skala = t.abs().max().item() / 127
    return torch.round(t / skala).clamp(-127, 127).to(torch.int64), skala


with torch.no_grad():
    W1_q, s_w1 = kwantyzuj(siec_float.warstwa1.weight)
    W2_q, s_w2 = kwantyzuj(siec_float.warstwa2.weight)

    # skala aktywacji ukrytych z części danych treningowych
    s_a = F.relu(siec_float.warstwa1(x_train[:5000])).max().item() / 127

    # biasy jako liczby całkowite w skali akumulatora
    b1_q = torch.round(siec_float.warstwa1.bias / s_w1).to(torch.int64)
    b2_q = torch.round(siec_float.warstwa2.bias / (s_w2 * s_a)).to(torch.int64)

    # inferencja na liczbach całkowitych (wejście ±1 jest już całkowite)
    akum1 = x_test.to(torch.int64) @ W1_q.T + b1_q
    a_q = torch.round(torch.clamp(akum1, min=0) * s_w1 / s_a).clamp(0, 127).to(torch.int64)
    akum2 = a_q @ W2_q.T + b2_q
    dokl_int8 = 100 * (akum2.argmax(1) == y_test).float().mean().item()

print("Dokładność int8:", round(dokl_int8, 2), "%")

fig, ax = plt.subplots(figsize=(7, 3.8))
slupki = ax.bar(["float32", "int8", "1 bit (XNOR)"], [dokl_float, dokl_int8, dokl_1bit], color=["gray", "orange", "steelblue"])
ax.bar_label(slupki, fmt="%.2f%%")
ax.set_ylim(80, 100)
ax.set_ylabel("Dokładność na 10 000 obrazów [%]")
ax.set_title("Ta sama sieć 784-32-10 w trzech precyzjach")
plt.tight_layout()
plt.show()

warstwy = [(784, 32), (32, 10)]
f_zegara = 100e6

liczba_wag = sum(n_wej * n_wyj for n_wej, n_wyj in warstwy)
bram_bity = 36 * 1024

pamiec = {"1 bit": liczba_wag * 1, "int8": liczba_wag * 8, "float32": liczba_wag * 32}
for nazwa, bity in pamiec.items():
    print(f"{nazwa:8s} {bity:7d} bitów = {bity / 8 / 1024:5.1f} KB = {math.ceil(bity / bram_bity)} BRAM36")


"""Zestawienie wyników"""
print(f"{'Dokładność 1 bit (PyTorch, 10 000 obr.)':42s} {dokl_1bit:.2f} %")
print(f"{'Dokładność 1 bit (MyHDL, ' + str(N) + ' obr.)':42s} {dokl_myhdl:.2f} %")
print(f"{'Dokładność int8':42s} {dokl_int8:.2f} %")
print(f"{'Dokładność float32':42s} {dokl_float:.2f} %")
print(f"{'Zgodność MyHDL z referencją':42s} {zgodne} / {N}")
print(f"{'Takty na obraz (W=32)':42s} {takty_obraz}")
print(f"{'Czas na obraz: sprzęt @100 MHz':42s} {takty_obraz / f_zegara * 1e6:.2f} µs")
print(f"{'Czas na obraz: Python':42s} {czas_python * 1e6:.0f} µs")
print(f"{'Czas na obraz: symulacja MyHDL':42s} {czas_myhdl * 1e6:.0f} µs")
print(f"{'Pamięć wag 1 bit / int8':42s} {pamiec['1 bit'] / 8 / 1024:.1f} KB / {pamiec['int8'] / 8 / 1024:.1f} KB")

akcelerator(Signal(bool(0)), Signal(bool(0)), Signal(bool(0)), Signal(intbv(0, min=0, max=25)),
            Signal(intbv(0)[32:]), Signal(bool(0)), Signal(intbv(0, min=0, max=10))
            ).convert(hdl="Verilog", name="akcelerator")


# !pip install -q yowasp-yosys
# !yowasp-yosys -q -p "read_verilog akcelerator.v; synth_xilinx -top akcelerator; tee -o zasoby.txt stat"
import re

komorki = {}
for liczba, nazwa in re.findall(r"^\s+(\d+)\s+(\w+)\s*$", open("zasoby.txt").read(), re.M):
    komorki[nazwa] = int(liczba)

print("LUT:   ", sum(v for k, v in komorki.items() if re.fullmatch(r"LUT\d", k)))
print("FF:    ", sum(v for k, v in komorki.items() if k.startswith("FD")))
print("BRAM36:", komorki.get("RAMB36E1", 0) + 0.5 * komorki.get("RAMB18E1", 0))
print("DSP:   ", komorki.get("DSP48E1", 0))
