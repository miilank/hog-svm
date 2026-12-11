### Pokretanje

Postoje dvije verzije rjesenja. Obje daju isti rezultat (MAE 0.65) i pokrecu se iz korijena projekta:

- `index.py` - pri svakom pokretanju obucava SVM iz foldera `train` (`train/pos` i `train/neg`), pa zatim broji kocke na snimcima. Potrebni su folder `train` i biblioteka scikit-learn.

      python index.py data

- `index_v2.py` - koeficijenti obucenog SVM-a (`COEF` i `BIAS`) su upisani direktno u kod, pa nije potreban ni folder `train` ni scikit-learn. Ova verzija je predata, jer sistem za predaju dobija samo jedan fajl.

      python index_v2.py data

Koeficijenti za `index_v2.py` su dobijeni iz istog foldera `train`, na nacin opisan u docstring-u funkcije `main` u `index_v2.py`, a ispis je sacuvan u `tezine.txt`.

Argument `data` je folder u kojem se nalaze `count.csv` i folder `videos`. Ako se ne navede, koristi se `data`. Program ispisuje MAE.


### Teorija - HOG (https://youtu.be/28xk5i1_7Zc?list=LL)

Hog ne prepoznaje nista sam. On sliku pretvara u niz brojeva koji opisuje oblik objekta preko ivica. Taj niz brojeva se zove vektor osobina. Ideja je da se objekat najbolje vidi gdje su ivice i u kom pravcu idu. Boje nisu bitne.

Prvi korak je da isijecemo dio slike i uradimo resize (npr. 64x128) i podijelimo ga na grid 8x16, gdje je svako polje u gridu celija od 8x8px.

Dakle, gledaju se pikseli gdje se svjetlina naglo mijenja. Pitanje je koliko se brzo mijenja svjetlina oko piksela i u kom pravcu. Promjena po X: desno - lijevo. Promjena po Y: dole - gore. Na slici su stavljene apsolutne vrijednosti, ali u pravom racunu se uzima razlika sa predznakom, jer predznak kaze na koju stranu svjetlina raste. Dakle samo se porede susjedi posmatranog piksela, ignorisu se pikseli u coskovima. Magnituda, odnosno koliko je ivica jaka, ide po Pitagori. Sto je manja, to je ivica slabija, a ako je 0, ivice nema. Na ravnoj povrsini, npr. nebu, susjedi su skoro isti, pa je magnituda blizu 0.

Dobili smo pravougli trougao gdje je hipotenuza magnituda, a X i Y katete i samo pomocu arctan racunamo ugao.

Primjer i sta ti parametri govore:

| X | Y | Y/X | ugao | sta to znaci |
|---|---|---|---|---|
| 50 | 0 | 0 | **0°** | svjetlina se mijenja samo lijevo–desno, dakle ivica je **uspravna** |
| 30 | 30 | 1 | **45°** | mijenja se podjednako u oba pravca, ivica je **kosa** |
| 0 | 50 | dijeljenje nulom | **90°** | mijenja se samo gore–dolje, ivica je **vodoravna** |

*Na slici u arctan pise X/Y, to je drugacija konvencija, gdje se ugao mjeri od uspravne ose. Kod nje je sve obrnuto: ugao 0 znaci da se svjetlina mijenja gore-dolje, pa je ivica vodoravna. Konvencija koju mi koristimo je arctan(Y/X), kao kod Dalal i Triggs i u OpenCV-u.

![Racunanje gradijenta: magnituda i ugao](docs/images/image.png)

Sada koristimo magnitudu i uglove, da izracunamo vektore osobina. Samo su neke vrijednosti popunjene. Uglovi su od 0 do 180 stepeni, a ne do 360, jer je ivica ista bez obzira da li se ide od tamnog ka svijetlom ili od svijetlog ka tamnom (ugao 30 i ugao 210 su ista ivica). Tih 0 do 180 stepeni se podijeli u 9 stubova (vektor osobina je velicine 9). Gledamo sad za svaki ugao 'corresponding' magnitudu i upisujemo u stubice. Ako je stepen npr 30, onda odgovarajucu magnitudu dijelim na pola i upisujem i u 20 i u 40 stubic po 30. Za 25 se magnituda dijeli proporcionalno udaljenosti: 25 je za 5 udaljeno od 20, a za 15 od 40, pa 3/4 magnitude ide u stubic 20, a 1/4 u stubic 40 (za magnitudu 60 to je 45 i 15). I onda se to uradi za svaki piksel i brojevi u stubicima se saberu. Vektor osobina cini skup zbirova po stubicima. Vektor je velicine 9, a moze se predstaviti kao matrica 9x1. Moze se predstaviti i pomocu strelica (vektora) gdje je duzina zbir po stubicu, a ugao je normalno ugao, pod tim uglom se i crta.

![Histogram gradijenata jedne celije](docs/images/image-4.png)

Dakle, racunamo feature vector velicine 9 za svaku celiju 8x8.

![Feature vector velicine 9 za svaku celiju](docs/images/image-5.png)

Dalje, kombinujemo 4 takva feature vektora (blok od 2x2 celije) da dobijemo concatenated feature vector velicine 36.

![Blok od 2x2 celije daje vektor velicine 36](docs/images/image-6.png)

Blok se pomjera udesno za jednu celiju (blokovi se preklapaju), pa za 8 celija u redu na kraju imamo 7 kombinovanih feature vektora.

Preklapanje blokova omogucava dvije stvari. Prvo, ista celija ulazi u vise blokova (do 4) i u svakom se normalizuje u odnosu na drugi dio slike, pa HOG manje zavisi od osvjetljenja bas tog dijela slike. Drugo, ako vazna ivica padne na granicu dva bloka, uvijek postoji blok u kojem je cijela, pa se HOG manje mijenja kada se objekat pomjeri za nekoliko piksela. Cijena je duzi vektor: za 64x128 sa preklapanjem ima 7x15 = 105 blokova (3780 vrijednosti), a bez preklapanja 4x8 = 32 bloka (1152 vrijednosti).

![Pomjeranje bloka udesno](docs/images/image-7.png)

Tako se pomjeramo za jedno polje grida nadole dok ne dodjemo do desnog donjeg coska. Za 8x16 grid imamo 7x15 feature vektora velicine 36. I dobili smo na kraju HOG feature 3780. Vidimo da prije HOG-a osobu u originalnoj velicini 150x300 opisuje sirina x duzina = 45000 brojeva, dok posle HOG-a 3780.

![7x15 blokova, ukupno 3780 vrijednosti](docs/images/image-8.png)

Recimo da hocemo da svaki piksel pomnozimo sa 2 da povecamo svjetlinu, ili da ga podijelimo sa 2 da smanjimo svjetlinu. Onda HOG feature nece biti isti za tu istu sliku, jer ce se i gradijenti pomnoziti sa 2. Zato se radi normalizacija bloka: prvo se 4 vektora velicine 9 spoje u vektor velicine 36, a zatim se svaki element tog vektora podijeli sa korijenom zbira kvadrata svih 36 vrijednosti. Nezavisno od toga da li je svaka vrijednost piksela pomnozena sa nekim brojem, dobice se ista vrijednost posle normalizacije, jer se taj broj "skrati". Ostaje samo odnos izmedju stubica, tj. oblik ivica.

Normalizuje se cijeli blok, a ne jedna celija, jer se tako uzima u obzir osvjetljenje sireg dijela slike. Posto se blokovi preklapaju, ista celija ulazi u vise blokova i u svakom je normalizovana malo drugacije.

![Normalizacija: [2, 4] i [4, 8] daju isti vektor](docs/images/image-9.png)

> PITANJE: KAKO CEMO POMOCU OVOGA ZNATI JE LI NESTO NA SLICI NEKI OBJEKAT KOJI SE TRAZI

Iz isjecka slike se izracuna HOG, to je X (3780 brojeva). "Human Model" sa slike je Coef, tj. koeficijenti (tezine) koje je linearni SVM naucio tokom obucavanja, nacrtani na istom gridu kao HOG. Svaki broj iz HOG-a se pomnozi sa svojim koeficijentom (a1*x1, a2*x2, ..., a3780*x3780). Slika "Output of convolving" prikazuje te proizvode prije sabiranja: svijetla mjesta su dijelovi slike koji su najvise uticali na odluku da je covjek. Na kraju se svi proizvodi saberu i doda se bias, i to je Y = X * Coef^T + bias. Ako je Y veci od 0, jeste covjek, a ako je manji od 0, nije. Ovo je detaljnije objasnjeno u dijelu o SVM-u.

![HOG features, naucene tezine SVM-a i odluka](docs/images/image-11.png)

Kako se trazi taj model objekta? Zasto ja znam koji cu model koristiti ako se podrazumijeva da ne znam sta je na slici?

Model se ne trazi i ne bira, vec ga SVM nauci iz primjera: pozitivnih (jeste objekat) i negativnih (nije objekat). Za svaki objekat se obucava poseban SVM, koji uci "objekat ili nije objekat".

### Teorija - SVM (https://youtu.be/bx1BQeL9-Jc)

Klasifikator je algoritam koji podatak svrstava u jednu od unaprijed poznatih kategorija (klasa). Unaprijed poznatih znaci da mi kazemo koje kategorije postoje (npr. telefon i tablet), a klasifikator za svaki novi podatak odlucuje kojoj pripada.

Recimo da su podaci jednodimenzioni, tj. svaki podatak opisuje samo jedan broj (feature), npr. velicina ekrana. Onda znamo da ako je ekran <7" onda je to telefon, a ako je >7" onda je to tablet. Za razdvajanje je dovoljna jedna tacka (7").

Recimo da su podaci dvodimenzioni, imamo Price i Units. Sada je svaki podatak tacka na grafiku, a podaci su podijeljeni u dvije grupe: - (skupi, prodaje se malo komada) i + (jeftini, prodaje se mnogo komada).

Sada hocemo da odvojimo podatke u dvije grupe, a za to nam treba linija. Na slici lijevo vidimo da ima vise linija koje razdvajaju grupe (L1, L2, L3, L4), pa je pitanje koja je najbolja. L1, L2 i L3 prolaze jako blizu nekih tacaka, pa bi nova tacka koja je malo drugacija lako zavrsila na pogresnoj strani. Zato je najbolja L4, jer je najdalje od obje grupe.

Na slici desno su oko L4 nacrtane dvije isprekidane linije koje prolaze kroz najblize tacke sa obje strane. Razmak izmedju njih je margina, i SVM trazi liniju sa najvecom marginom. Tacke koje leze na isprekidanim linijama, tj. najblize su liniji L4, se zovu potporni vektori (support vectors) i po njima je metod dobio ime. Samo one odredjuju gdje ce linija biti: ako se pomjeri tacka koja je daleko od L4, linija se ne mijenja. Kako se tacno racuna jednacina prave L4 je druga prica za sebe, to radi sklearn.

![Vise linija razdvaja podatke, L4 ima najvecu marginu](docs/images/svm-1.png)

Kada imamo jednacinu prave ax + by + c = 0, uzmemo koordinate podatka, uvrstimo ih u lijevu stranu (ax + by + c) i gledamo rezultat. Ako je rezultat <0, podatak je sa jedne strane prave i oznacimo ga sa -, a ako je >0, sa druge strane je i oznacimo ga sa +. Ovo je SVM klasifikacija.

Primjer sa slike: prava L4 je x - y = 0, tj. a = 1, b = -1, c = 0 (x je Units, y je Price).
- tacka (1, 5): 1 - 5 = -4, dakle -
- tacka (1, 3): 1 - 3 = -2, dakle -
- tacka (3, 5): 3 - 5 = -2, dakle -
- tacka (2, 1): 2 - 1 = 1, dakle +
- tacka (3, 2): 3 - 2 = 1, dakle +
- tacka (5, 1): 5 - 1 = 4, dakle +

![Uvrstavanje tacaka u jednacinu prave L4](docs/images/svm-2.png)

Osim znaka, bitna je i velicina rezultata (magnituda). Sto je tacka dalje od prave L4, to je rezultat veci po apsolutnoj vrijednosti (tacka (1, 5) daje -4, a tacka (1, 3) daje -2, pa je (1, 5) dalje od prave). Sto je tacka dalje od prave, to je klasifikator sigurniji u odluku (veci confidence). Ako je tacka skoro na pravoj L4 (npr. rezultat -0.001 ili 0.001), znak i dalje kaze kojoj grupi pripada, ali je confidence jako mali, jer bi mala promjena tacke prebacila na drugu stranu.

Na osnovu znaka znam kojoj grupi podatak pripada, a na osnovu magnitude znam koliko sam siguran da je predvidjanje tacno.

*Rezultat ax + by + c nije bas udaljenost tacke od prave, ali joj je proporcionalan. Prava udaljenost se dobije kada se rezultat podijeli sa korijenom iz (a^2 + b^2). Za L4 je to korijen iz 2, pa je npr. prava udaljenost tacke (1, 5) jednaka 4 / 1.41 = 2.83.

![Znak odredjuje klasu, magnituda confidence](docs/images/svm-3.png)

### Treniranje i testiranje SVM (https://youtu.be/O1XUiKjvprA)

Prije nego sto klasifikator moze da nam da rezultat mora prvo biti treniran. Tamo mu dajemo trening skup (podatke za koje znamo labelu, + ili -), a on nadje jednacinu prave koja najbolje razdvaja te dvije grupe. Rezultat treniranja su koeficijenti a, b i c, i tako znamo koja je linija u pitanju. Kada imamo liniju, testiramo je nad test skupom (podaci koje SVM nije vidio, a mi znamo labelu) da vidimo da li klasifikator radi dobro.

Primjer sa slike: sklearn je iz trening skupa izracunao a = -0.0035714, b = 0.00571416, c = 1.377e-05 (ovdje je x Price, a y Units). Za test podatak (225, 325):

225 * -0.0035714 + 325 * 0.00571416 + 1.377e-05 = -0.803565 + 1.857102 = 1.053 > 0, dakle +, sto je tacno.

Za test podatak (700, 225):

700 * -0.0035714 + 225 * 0.00571416 + 1.377e-05 = -2.49998 + 1.285686 = -1.214 < 0, dakle -, sto je tacno.

U sklearn-u se koeficijenti nalaze u clf.coef_ (a, b), a slobodan clan u clf.intercept_ (c). Rezultat ax + by + c za neki podatak vraca clf.decision_function, a clf.predict vraca samo klasu, tj. znak.

![Trening skup, nauceni koeficijenti i testiranje](docs/images/svm-4.png)

### Koliko koeficijenata ima SVM i zapis preko matrica

Koliko je dimenzija, toliko treba brojeva da opise jedan podatak, i SVM za svaki od tih brojeva uci po jedan koeficijent (tezinu). Plus uvijek ima jedan slobodan clan (bias) koji pomjera granicu.

| dimenzija | granica | jednacina | koeficijenti + bias |
|---|---|---|---|
| 1D | tacka | ax + b | 1 + 1 |
| 2D | prava | ax + by + c | 2 + 1 |
| 3D | ravan | ax + by + cz + d | 3 + 1 |
| nD | hiperravan | a1*x1 + a2*x2 + ... + an*xn + b | n + 1 |

> PITANJE: ZASTO SVM IMA KOEFICIJENATA KOLIKI JE HOG

Jedan isjecak slike nakon HOG-a je opisan sa 3780 brojeva (x1, x2, ..., x3780). To znaci da je svaki isjecak jedna tacka u prostoru sa 3780 dimenzija, isto kao sto je telefon tacka (Price, Units) u 2D. U 2D SVM uci 2 koeficijenta, jedan za Price i jedan za Units. U 3780D SVM uci 3780 koeficijenata, po jedan za svaki broj iz HOG vektora, plus 1 bias. Ukupno 3781 broj.

Svaki koeficijent kaze koliko je taj broj iz HOG vektora bitan i u kom smjeru gura odluku. Npr. ako je neki koeficijent velik i pozitivan, znaci da jaka ivica u tom stubicu te celije govori "jeste objekat". Ako je blizu 0, taj stubic skoro nista ne utice na odluku. Kada se tih 3780 koeficijenata nacrta na istom gridu kao HOG, dobije se slika "Human Model" iz HOG dijela.

Granica se ne moze nacrtati jer ima 3780 dimenzija, ali princip je isti kao sa linijom na papiru: uvrstim HOG vektor u jednacinu i gledam znak i magnitudu.

> PITANJE: KAKO SE TO ZAPISE PREKO MATRICA

Umjesto da se pise ax + by + cz, koeficijenti se stave u jedan vektor, a podatak u drugi, pa se pomnoze (skalarni proizvod, dot product): odgovarajuci elementi se pomnoze i sve se sabere.

Formula sa slike je Y = X * Coef^T + bias, gdje je:
- X podatak zapisan kao red (matrica 1 x n)
- Coef koeficijenti zapisani kao red (matrica 1 x n), a ^T znaci transponovano, tj. red se okrene u kolonu (matrica n x 1)
- red (1 x n) puta kolona (n x 1) daje jedan broj (1 x 1)

1D:
```
[x] * [a] + b = a*x + b
```

2D:
```
[x  y] * [a]  + c = a*x + b*y + c
         [b]
```

3D:
```
[x  y  z] * [a]  + d = a*x + b*y + c*z + d
            [b]
            [c]
```

HOG (3780D):
```
[x1  x2  ...  x3780] * [a1   ]  + b = a1*x1 + a2*x2 + ... + a3780*x3780 + b
                       [a2   ]
                       [...  ]
                       [a3780]
```

*X je u nasem slucaju HOG vektor jednog isjecka (1 x 3780), Coef su koeficijenti koje je SVM naucio na treningu, a Y je jedan broj ciji znak kaze da li je objekat ili nije, a magnituda koliko je SVM siguran. HOG (X) se mijenja za svaki isjecak, a Coef i bias su uvijek isti, jer ih SVM nauci jednom.

```
         HOG isjecka              koeficijenti SVM-a
[x1  x2  ...  x3780]   *   [a1   ]   +  b   =   Y
                           [a2   ]
                           [...  ]
                           [a3780]
      (1 x 3780)            (3780 x 1)        (1 x 1)
```

Dakle, zapis preko matrica je samo kraci nacin da se napise ista jednacina, bez obzira na to da li ima 2 ili 3780 dimenzija.

Isto se moze uraditi za vise podataka odjednom: ako X ima m redova (m isjecaka, svaki je jedan red od 3780 brojeva), onda je X matrica m x 3780, i X * Coef^T daje m x 1, tj. po jedan rezultat za svaki isjecak. Ovako sklearn racuna za cijeli test skup odjednom.

![Granica u 1D, 2D i 3D i zapis preko matrica](docs/images/svm-5.png)

---

> PITANJE: KOJA MAGNITUDA, HOG ILI SVM

Rijec magnituda se koristi za dvije razlicite stvari:
- Magnituda u HOG-u je jacina ivice jednog piksela. Racuna se po Pitagori, korijen iz (X^2 + Y^2), gdje su X i Y promjene svjetline lijevo-desno i gore-dolje. Npr. korijen iz (30^2 + 50^2) = 58. Racuna se dok se pravi HOG vektor.
- Magnituda u SVM-u je apsolutna vrijednost rezultata Y = X * Coef^T + bias, tj. rezultat bez znaka. Npr. za Y = -4 magnituda je 4. Govori koliko je tacka daleko od granice, tj. koliko je SVM siguran u odluku. Racuna se kada SVM odlucuje.

Dakle, HOG magnituda kaze koliko je jaka ivica, a SVM magnituda koliko je SVM siguran.

---

> Rezimirano

Dakle, imamo HOG deskriptor isjecka (X). Treba nam "Human Model", tj. koeficijenti (Coef) koje SVM nauci na trening skupu tako da granica izmedju pozitivnih i negativnih primjera ima najvecu marginu. Ti isti koeficijenti se zatim primjenjuju na test skup i na svaku novu sliku. HOG se pomnozi sa koeficijentima element po element, i to je "Output of convolving with human model". Kada se svi ti proizvodi saberu i doda se bias, dobije se Y. Po znaku od Y znam da li je na slici covjek (objekat za koji je SVM treniran) ili nije.

---