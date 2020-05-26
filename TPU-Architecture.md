# 3 TPU Architecture

La figura 3.1 mostra il diagramma a blocchi di una TPU. <br> <br>

![Architettura di una TPU](http://3s81si1s5ygj3mzby34dq6qf-wpengine.netdna-ssl.com/wp-content/uploads/2017/04/Jouppi1.jpg)
 <br><br> __Fig 3.1__ : Diagram block di una TPU v1 

<br>

La TPU include diverse unità computazionali:

* **Matrix Multiplier Unit (MXU)**:una struttura costituita da 65.536 unità moltiplicative ed additive ad 8-bit per il calcolo matriciale
* **Buffer Unificato(UB)**:24MB di SRAM utilizzati come registri
* **Unità di attivazione(AU)**:Effettua le operazioni non lineari di attivazione 

La **TPU** è progettata come un coprocessore nel bus **PCIe I/O**, questo gli permette di essere inserito in maniera più pratica nei server già esistenti.<br>
Per semplificare il processo di hardware design e di debugging, **il server host invia le istruzioni tramite il bus PCIe** direttamente alla TPU per essere eseguite, al posto di avere una TPU che preleva direttamente le istruzioni. Per questo motivo la TPU somiglia di più ad una FPU che ad una GPU, che fetcha le istruzioni direttamente dalla propria memoria.<br>
**Infine i risultati vengono restituiti all'host tramite l’interfaccia PCIe**. Con questo modello, l'acceleratore può velocizzare le operazioni a matrice lunghe e costose, mentre l'host gestisce tutto il resto.<br><br> 
Esistono 3 forme di dati che attraversano l'interfaccia PCIe: i **pesi** (DDR3),le **attivazioni** (UB) e le **istruzioni di controllo** (colorate in rosso). <br>
* I **pesi** sono i parametri di cui la rete neurale ha bisogno per effettuare le operazioni matriciali. Essi sono immagazzinati all'interno di un chip DDR3 DRAM ,chiamato weight memory, il quale è connesso alla Host Interface che inserisce tutti i parametri necessari al momento del caricamento del modello. Prima del calcolo, i pesi vengono letti da DDR3 in Weight FIFO, il quale permette di precaricare il set di pesi successivo mentre stiamo calcolando il batch corrente.<br>
* Il **Buffer Unificato** contiene tutte le attivazioni ricevute dall'Host Interface tramite dei controllori DMA i quali trasferiscono i dati dalla CPU host al buffer unificato. Durante il funzionamento l'host deve accedere rapidamente a questo buffer, per leggere i risultati e scrivere nuovi input. Il buffer unificato è direttamente collegato alla MXU e contiene fino a 384 matrici di attivazione con dimensioni 256x256. Queste attivazioni vengono lette e scritte molto frequentemente. Durante l'esecuzione di un modello di rete neurale il buffer unificato passa le varie funzioni alla MXU che eseguirà le operazioni matriciali. La MXU prende in input i dati del buffer e i pesi del Weight FIFO. Una volta terminata l'esecuzione la MXU riscrive nel buffer unificato gli output tramite degli accumulatori e  attraverso una pipeline di attivazione. Innanzitutto gli accumulatori raccolgono i dati dall'MXU, Quindi, la pipeline di attivazione applica funzioni di rete neurale standard (come Sigmoide, ReLU e Maxpool). Al termine dell'esecuzione, possiamo rimettere l'output nel buffer unificato, pronto per la fase successiva di elaborazione.

* Infine c'è il **Flusso di Controllo** il quale si occupa del controllo delle operazioni della MXU,il controllo dei pesi caricati dalla Weight FIFO o le operazioni eseguite dalla pipeline di attivazione. 

![](https://miro.medium.com/max/948/1*g28tUKezuhGPU9_t-rmgmg.png)<br> __Fig 3.2__: Planimetria di una matrice di una TPU
<br><br>

Riassumendo possiamo elencare i vari passaggi durante l'esecuzione di una TPU:<br>
**1.** Inizialmente** il buffer e il chip DDR3 sono vuoti.<br>
**2.** L'utente carica un modello compilato in TPU, posizionando i pesi nella memoria DDR3<br>
**3.** L'host riempie il buffer di attivazione con i valori di input<br>
**4.** Un segnale di controllo viene inviato per caricare uno strato di pesi nella MXU (attraverso il Weight FIFO)<br>
**5.** L'host innesca l'esecuzione e le attivazioni si propagano attraverso la MXU e negli accumulatori<br>
**6.** All'uscita degli output, vengono eseguiti attraverso la pipeline di attivazione e i nuovi layer sostituiscono quelli vecchi nel buffer<br>
**7.** Ripetiamo i passi da 4 a 6 fino a raggiungere l'ultimo livello<br>
**8.** Le attivazioni dell'ultimo livello vengono rinviate al computer host<br>


## 3.1 Il systolic array 

![](http://3s81si1s5ygj3mzby34dq6qf-wpengine.netdna-ssl.com/wp-content/uploads/2017/04/Jouppi2.png)
![](https://storage.googleapis.com/gweb-cloudblog-publish/images/tpu-17u39j.max-500x500.PNG)
![](https://i.ibb.co/KKL18PK/stylostic-array.png)

## 3.2? Instruction set?

## 3.2 Software Architecture 




## 3.3 TPU versions