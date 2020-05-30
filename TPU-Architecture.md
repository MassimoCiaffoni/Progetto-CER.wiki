# 3 TPU Architecture

## 3.1 Cloud TPU

Le **Cloud TPU** consentono di eseguire elevati carichi di lavoro di apprendimento automatico sull'hardware dell'acceleratore TPU di Google utilizzando **TensorFlow**.
Un singolo dispositivo TPU Cloud è composto da **quattro chip, ognuno dei quali ha due core TPU** che contengono un'unità a matrice multipla (MXU) progettate per accelerare i programmi dominati da moltiplicazioni e convoluzioni di matrice. Ognuno degli 8 core della Cloud TPU è **collegato ad uno o più un host (CPU).** <br>
Gli host recuperano i dati dal file system o dalla memoria locale, eseguono dei processi di preelaborazione sui dati e quindi trasferiscono i dati preelaborati sui core TPU. Consideriamo queste tre fasi della gestione dei dati eseguite dall'host individualmente e ci riferiamo alle fasi come:  1) Archiviazione, 2) Preelaborazione, 3) Trasferimento
<br><br>

![](https://cloud.google.com/tpu/docs/images/inceptionv3onc--tpus.png?hl=it) <p>__Fig 3.1__: Fasi di elaborazione dei dati in una Cloud TPU
<br><br><br>
### 3.1.1 TPU configurations
Le Cloud TPU sono disponibili nei Google data centers in due diverse configurazioni:
* **Single Device TPUs:** In tale configurazione è presente un solo dispositivo TPU. Per i TPU a dispositivo singolo i chip sono interconnessi sul dispositivo in modo tale che la comunicazione tra i chip non richiede CPU host o risorse di rete host. 
<br><br>
![](https://cloud.google.com/tpu/docs/images/tpu--sys-arch1-device.png?hl=it) <p>__Fig 3.2__:Schema di funzionamento di una Single Device TPU
<br><br>
* **TPU pods:** Una configurazione pod TPU presenta più dispositivi TPU collegati tra loro tramite una connessione di rete ad alta velocità dedicata. Gli host nel nodo TPU distribuiscono i carichi di lavoro di apprendimento automatico su tutti i dispositivi TPU.
<br><br>
![](https://cloud.google.com/tpu/docs/images/tpu--sys-arch1-pod.png?hl=it) <p>__Fig 3.3__: Schema di funzionamento di pod TPU
<br><br>
In un pod TPU, i chip sono interconnessi sul dispositivo in modo che la comunicazione tra chip non richieda risorse di rete host o CPU host. Inoltre, ciascuno dei dispositivi TPU in un pod  è collegato l'uno all'altro tramite reti ad alta velocità dedicate che non richiedono nemmeno CPU host o risorse di rete host.

<br><br>
![](https://cloud.google.com/tpu/docs/images/tpu--sys-arch5-v2pod-slices.png?hl=it) <p>__Fig 3.4__:Pod TPU v2
<br><br><br>  


### 3.1.2 TPU versions
Esistono diverse versioni di TPU con caratteristiche hardware specifiche. Ogni versione definisce l'architettura per ciascun core TPU, la quantità di **memoria ad alta larghezza di banda (HBM)** per ciascun core, le interconnessioni tra i core su ciascun dispositivo TPU e le interfacce di rete disponibili per la comunicazione tra dispositi. In particolare sono due le versioni attualmente utilizzate:

**1) TPU v2:**
 * 8 GiB di HBM per ogni core in TPU
 * Una MXU per ogni core TPU
 * Fino a 512 core TPU totali e 4 TiB di memoria totale in un pod TPU

 **2) TPU v3:**
 * 16 GiB di HBM per ogni core in TPU
 * Due MXU per ogni core TPU
 * Fino a 2048 core TPU totali e 32 TiB di memoria totale in un Pod TPU

![](https://cloud.google.com/tpu/docs/images/tpu--sys-arch4.png?hl=it)

<br><br><br><br>


## 3.2 Software Architecture

Quando si esegue un'applicazione, TensorFlow genera un **grafo di calcolo** e lo invia a un nodo TPU tramite un **segnale gRPC**. Il tipo di TPU selezionata per il nodo determina il numero di dispositivi disponibili per il carico di lavoro. Il nodo TPU **compila il grafo di calcolo e invia il programma binario** a uno o più dispositivi per l'esecuzione, infine trasmette gli input a uno o più dispositivi per il consumo.

Lo schema a blocchi mostrato in figura 3.5  mostra l'architettura del software Cloud TPU,la quale è costituita da diversi elementi:

![](https://cloud.google.com/tpu/docs/images/tpu--sys-arch2.png?hl=it)<p>__Fig 3.5__:Architettura software di una Cloud TPU

* **TPU Estimator:** Gli stimatori TPU sono un insieme di API di alto livello basate sugli [Estimatori Tensorflow](https://www.tensorflow.org/guide/estimator) che semplificano la costruzione di modelli per la TPU cloud. Essi permettono di tradurre i programmi in operazioni Tensorflow.

* **Tensorflow Client:** Il Client Tensorflow prende le operazioni Tensorflow e le converte in un grafo di calcolo da inviare al server.
* **Tensorflow Server:** Un server TensorFlow viene eseguito su un server Cloud TPU. Quando il server riceve un grafo computazionale dal client, il server esegue le seguenti azioni:

   **1.** Carica gli input dal Cloud Storage <br>
   **2.** Partiziona il grafo in porzioni che possono essere eseguite su una TPU Cloud e quelle che devono essere eseguite 
       su una CPU <br>
   **3.** Genera operazioni XLA corrispondenti al sotto-grafo che deve essere eseguito su Cloud TPU <br>
   **4.** Richiama il compilatore XLA <br>

* **XLA Compiler:** XLA è un compilatore  che accetta come input le operazioni HLO (High Level Optimizer) prodotte dal server TensorFlow. XLA genera codice binario da eseguire su Cloud TPU, inclusa la gestione dei dati dalla memoria su chip alle unità di esecuzione hardware e la comunicazione tra chip. Il codice binario generato viene dunque caricato su Cloud TPU utilizzando la connettività PCIe tra il server e Cloud TPU che viene quindi avviato per l'esecuzione.



## 3.3 Hardware Architecture
La figura 3.6 mostra il diagramma a blocchi di una TPU. <br> <br>

![Architettura di una TPU](http://3s81si1s5ygj3mzby34dq6qf-wpengine.netdna-ssl.com/wp-content/uploads/2017/04/Jouppi1.jpg)
 <br><br> __Fig 3.6__ : Diagram block di una TPU v1 

<br>

La TPU include diverse unità computazionali:

* **Matrix Multiplier Unit (MXU)**:Una struttura costituita da 65.536 unità moltiplicative ed additive ad 8-bit per il calcolo matriciale
* **Buffer Unificato(UB)**:24MB di SRAM utilizzati come registri
* **Unità di attivazione(AU)**:Effettua le operazioni non lineari di attivazione 

La **TPU** è progettata come un coprocessore nel bus **PCIe I/O**, questo gli permette di essere inserito in maniera più pratica nei server già esistenti.<br>
Per semplificare il processo di hardware design e di debugging, **il server host invia le istruzioni tramite il bus PCIe** direttamente alla TPU per essere eseguite, al posto di avere una TPU che preleva direttamente le istruzioni. Per questo motivo la TPU somiglia di più ad una FPU che ad una GPU, che fetcha le istruzioni direttamente dalla propria memoria.<br>
**Infine i risultati vengono restituiti all'host tramite l’interfaccia PCIe**. Con questo modello, l'acceleratore può velocizzare le operazioni a matrice lunghe e costose, mentre l'host gestisce tutto il resto.<br><br> 
Esistono 3 forme di dati che attraversano l'interfaccia PCIe: i **pesi** (DDR3),le **attivazioni** (UB) e le **istruzioni di controllo** (colorate in rosso). <br>
* I **pesi** sono i parametri di cui la rete neurale ha bisogno per effettuare le operazioni matriciali. Essi sono immagazzinati all'interno di un chip DDR3 DRAM ,chiamato weight memory, il quale è connesso alla Host Interface che inserisce nel chip tutti i parametri necessari al momento del caricamento del modello. Prima del calcolo, i pesi vengono letti da DDR3 in Weight FIFO, il quale permette di precaricare il set di pesi successivo mentre stiamo calcolando il batch corrente.<br>
* Il **Buffer Unificato** contiene tutte le attivazioni funzionali al nostro modello. Esse sono ricevute dall'Host Interface tramite dei controllori DMA i quali trasferiscono i dati dalla CPU host al buffer unificato. Durante il funzionamento l'host deve accedere rapidamente a questo buffer, per leggere i risultati e scrivere nuovi input. Il buffer unificato è direttamente collegato alla MXU e contiene fino a 384 matrici di attivazione con dimensioni 256x256. Queste attivazioni vengono lette e scritte molto frequentemente. Durante l'esecuzione di un modello di rete neurale il buffer unificato passa le varie funzioni alla MXU che eseguirà le operazioni matriciali. La MXU prende in input i dati del buffer e i pesi del Weight FIFO. Una volta terminata l'esecuzione la MXU riscrive nel buffer unificato gli output tramite degli accumulatori e  attraverso una pipeline di attivazione. Innanzitutto gli accumulatori raccolgono i dati dall'MXU, Quindi, la pipeline di attivazione applica funzioni di rete neurale standard (come Sigmoide, ReLU e Maxpool). Al termine dell'esecuzione, possiamo rimettere l'output nel buffer unificato, pronto per la fase successiva di elaborazione.

* Infine c'è il **Flusso di Controllo** il quale si occupa del controllo delle operazioni della MXU,il controllo dei pesi caricati dalla Weight FIFO o le operazioni eseguite dalla pipeline di attivazione. 

![](https://miro.medium.com/max/948/1*g28tUKezuhGPU9_t-rmgmg.png)<br> __Fig 3.7__: Planimetria di una TPU
<br><br>

Riassumendo possiamo elencare i vari passaggi durante l'esecuzione di una TPU:<br>
**1.** Inizialmente il buffer e il chip DDR3 sono vuoti.<br>
**2.** L'utente carica un modello compilato in TPU, posizionando i pesi nella memoria DDR3<br>
**3.** L'host riempie il buffer di attivazione con i valori di input<br>
**4.** Un segnale di controllo viene inviato per caricare uno strato di pesi nella MXU (attraverso il Weight FIFO)<br>
**5.** L'host innesca l'esecuzione e le attivazioni si propagano attraverso la MXU e negli accumulatori<br>
**6.** All'uscita degli output, vengono eseguiti attraverso la pipeline di attivazione e i nuovi layer sostituiscono quelli vecchi nel buffer<br>
**7.** Ripetiamo i passi da 4 a 6 fino a raggiungere l'ultimo livello<br>
**8.** Le attivazioni dell'ultimo livello vengono rinviate al computer host<br>
<br>

### 3.3.1 Il systolic array 

Per implementare un processore a matrice su larga scala, la MXU presenta delle architetture drasticamente diverse rispetto alle tipiche CPU e GPU, chiamate **systolic array**. La scelta del nome deriva dal fatto che i dati scorrono attraverso il chip ad ondate, ricordando il modo in cui il cuore pompa il sangue. Il particolare tipo di array sistolico nella MXU è **ottimizzato per la potenza e l'efficienza dell'esecuzione delle moltiplicazioni di matrice** e non è adatto per il calcolo per scopi generici. Le CPU ,infatti ,essendo processori di uso generale sono progettate per eseguire quasi tutti i calcoli. Per implementare questa generalità, le CPU memorizzano i valori nei registri e un programma indica alle ALU quali registri leggere, l'operazione da eseguire e il registro in cui inserire il risultato. Dunque un programma è costituito da una sequenza di queste operazioni di lettura/scrittura. Tutte queste funzionalità che supportano la generalità (registri, ALU e controllo programmato) hanno costi in termini di potenza e area del chip. Per una MXU, tuttavia, **la moltiplicazione della matrice riutilizza entrambi gli ingressi più volte durante la produzione dell'output**. Possiamo leggere ogni valore di input una volta, ma utilizzarlo per molte operazioni diverse **senza memorizzarlo in un registro**. Le ALU spazialmente adiacenti sono collegate fra loro ed effetuano solo operazioni di moltiplicazione ed addizione in schemi fissi, il che semplifica il loro design.

![](https://storage.googleapis.com/gweb-cloudblog-publish/images/tpu-17u39j.max-500x500.PNG)  <p>__Fig 3.8__: Differenze di calcolo tra CPU e TPU </p>
<br>



In generale un sistema sistolico consiste in un set di celle interconnesse chiamate "processing elements" (PE),ognuna delle quali può effettuare delle semplici operazioni. Le informazioni fluiscono direttamente nelle celle in maniera simile ai sistemi pipeline;infatti i sistemi sitolici sono simili a tali sistemi,ma diversi in alcune caratteristiche. Gli array sistolici possono essere bidimensionali e il flusso di dati può essere elaborato con diverse velocità e in diverse direzioni. A differenza dei sistemi pipeline, dove fluiscono solo i risultati, in un sistema sistolico fluiscono sia i risultati che gli input. Il flusso di dati negli array sistolici semplifica la logica di controllo ma non permette alle singole PE di andare in stallo, dunque se la larghezza di banda è insufficiente, l'intero array deve arrestarsi.

![](https://www.telesens.co/wp-content/uploads/2018/09/img_5ba82bde783ad.png)

All'interno della TPU un systolic array contiene fino a 256 × 256 = 65.536 ALU totali. Ciò significa che un TPU può elaborare 65.536 moltiplicazioni e addizioni di interi a 8 bit ogni ciclo. Durante l'esecuzione di questa enorme matrice moltiplicata, tutti i risultati intermedi vengono passati direttamente tra le 64K ALU senza alcun accesso alla memoria, riducendo significativamente il consumo energetico e aumentando la produttività. Poiché la TPU funziona a 700 MHz, essa può calcolare fino ad un totale di 92TFlops di operazioni. 
In confronto, una tipica CPU RISC può eseguire solo una o due operazioni aritmetiche per istruzione e le GPU possono eseguire migliaia di operazioni per istruzione. Con la TPU, un singolo ciclo di un'istruzione può richiamare centinaia di migliaia di operazioni. 


<br> Vediamo nel dettaglio cosa succede all'interno della MXU:

![](http://3s81si1s5ygj3mzby34dq6qf-wpengine.netdna-ssl.com/wp-content/uploads/2017/04/Jouppi2.png) <p>__Fig 3.10 :__ Unità a matrice multipla(MXU) di una TPU


La TPU utilizza un'architettura a peso fisso in cui i pesi sono precaricati nell'array MAC e le attivazioni vengono spostate dal buffer di memoria di attivazione. Le attivazioni si spostano orizzontalmente da sinistra a destra e le somme parziali si spostano verticalmente dall'alto verso il basso. I risultati del prodotto matriciale vengono inviati all'unità di attivazione che fornisce supporto hardware per le funzioni di attivazione comuni.






