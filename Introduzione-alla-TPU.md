
***
# 2 Introduzione alla TPU

Una **Tensor Processor Unit (TPU)** è un accelleratore IA sviluppato da Google specializzato nel risolvere problemi di deep learning.<br>
La decisione di costruire un’architettura così specifica deriva dal fatto che  in questo periodo storico siamo arrivati al limite dell’efficienza di un processore: infatti la [legge di Moore](https://it.wikipedia.org/wiki/Legge_di_Moore) per la quale la **complessità di un microprocessore raddoppia dopo 18 mesi** si scontra con il limite fisico della grandezza dei transistor, che nelle prossime soluzioni arriveranno anche ai **5nm** dell’architettura **ZEN 4 di AMD**.<br>
I limiti prestazionali delle soluzioni single core sono già state raggiunte verso il **2003** con i processori **Intel Core Duo**, successivamente per aumentare le prestazioni di una cpu si è puntato alle soluzioni multicore. Con il continuo avanzamento tecnologico e con una domanda di potenza di calcolo sempre maggiore i progettisti hanno iniziato a lavorare su architetture **DSA (Domain-specific architectures)**, cioè un processori **special Purpose** progettati per un dominio particolare, nel nostro caso il calcolo matriciale per il ML.<br>
**L’unità TPU** è costituita da un **circuito ASIC (application specific integreted circuit)**, un circuito integrato special purpose progettato per la risoluzione e accelerazione di compiti di intelligenza artificiale.<br>
La specificità  della progettazione degli **ASIC**, focalizzata sulla risoluzione di un unico problema, consente di raggiungere delle prestazioni in termini di velocità  di processamento e consumo elettrico difficilmente ottenibili con l’uso di soluzioni general purpose.
 ![Fig 2.0 Google Cloud TPU](https://miro.medium.com/proxy/1*0vvNdP5vhsAy2RXeBblQog.png) <p> __Fig 2.1__: Google Cloud TPUv2 <p>
<br> <br> <br><br> 



## 2.1 Why TPU?

 Le **reti neurali** permettono di trasformare e rappresentare i dati in maniera differente andando ad effettuare delle operazioni su dei tensori. Ogni neurone della rete neurale effettua delle operazioni che possiamo riassumere in questo modo:
* Moltiplico un dato di **input (x)** con un **peso (w)** 
* Sommo i risultati dei neuroni in modo da rappresentare il loro stato in un **singolo valore**
* Applico una **funzione di attivazione (f)** per modulare l'attività dei miei neuroni artificiali
 ![fig 2.1 Operazioni di una rete neurale](https://storage.googleapis.com/gweb-cloudblog-publish/original_images/Calculations_in_Neural_Networkgh5w.GIF) <p> __Fig 2.2__: Operazioni di una rete neurale </p>
<br> 
Questa sequenza di moltiplicazioni ed addizioni possono essere effettuate attraverso moltiplicazioni matriciali. Gli output di questa moltiplicazione matriciale vengono quindi ulteriormente elaborati da una funzione di attivazione. Anche quando si lavora con architetture di modelli di reti neurali molto più complesse, moltiplicare le matrici è spesso la fase più intensiva dal punto di vista computazionale dell'esecuzione.
Queste operazioni matematiche possono essere effettuate sia tramite CPU che tramite GPU .

<br> <br> <br>

### 2.1.1 CPU
La CPU è un processore **general purpose** la cui caratteristica principale è la sua flessibilità nell'eseguire molte tipologie di istruzioni. La CPU è una macchina scalare, dunque processa le istruzioni uno step alla volta; infatti essa immagazzina i risultati delle operazioni all'interno della sua memoria (i registri o la cache L1) per ogni singola istruzione. Questo frequente accesso alla memoria va a diminuire le prestazioni andando a creare un collo di bottiglia (Von Neuman bottleneck). Ad esempio, se consideriamo le operazioni all'interno di una rete neurale, nonostante le operazioni siano facilmente prevedibili,ogni **ALU (Arithmetic Logic Unit, che si occupa di effettuare le operazioni di moltiplicazione e addizione)** può eseguire le istruzioni una alla volta, accedendo alla memoria ad ogni ciclo, limitando il througput e consumando molta energia. Nonostante la CPU possa avere una velocità di clock dell'ordine dei GHz e sia possibile effettuare le operazioni in parallelo grazie alle tecniche di pipeline, il tempo di esecuzione di operazioni matriciali è ancora molto elevato e dunque il suo utilizzo è limitato a casi in cui sono utilizzati **piccoli dataset** .
<br> <br> <br> <br>
![Esempio di CPU ](https://qph.fs.quoracdn.net/main-qimg-96302962031a0a23ecf34b868d194161) <p> __Fig 2.3__: Esempio di calcolo di una CPU su una rete neurale
<br> <br> <br>

### 2.1.2 GPU

Un modo effettivo per aumentare le performance di operazioni matriciali è attraverso l'utilizzo di macchine vettoriali come le GPU. La GPU infatti è costituita da **migliaia di ALU** in un singolo processore le quali permettono di effettuare migliaia di addizioni e moltiplicazioni contemporaneamente. L'architettura delle GPU dunque è molto utilizzata nelle applicazioni in cui è richiesto un elevato parallelismo di istruzioni ,come ad esempio le moltiplicazioni matriciali all'interno di una rete neurale.
<br> <br> <br>
![CPU vs GPU](https://qph.fs.quoracdn.net/main-qimg-ee7d4757d5c7cdd1105f9e4aa267db22) <p> __Fig 2.4__: Differenze tra le architetture della CPU e GPU
<br><br> 

A differenza della CPU la GPU presenta una struttura diversa per quanto riguarda la memoria: ad ogni thread viene assegnato un registro e una memoria locale. I thread poi sono raggruppati in blocchi i quali possono accedere ad un area di **memoria condivisa**. La GPU, nonostante l'elevato parallelismo di istruzioni , per ogni singolo calcolo in migliaia di ALU deve accedere ai registri o alla memoria condivisa per leggere e archiviare i risultati del calcolo intermedio. Poiché la GPU esegue più calcoli paralleli sulle sue migliaia di ALU, spende anche proporzionalmente più energia nell'accesso alla memoria.
<br> <br>
![Esempio di GPU](https://qph.fs.quoracdn.net/main-qimg-fbbbcb17b7732e20d2658d5e76023beb) <p> __Fig 2.5__: Esempio di calcolo di una GPU su una rete neurale
<br> <br> <br>

### 2.1.3 TPU 
Un ulteriore modo per aumentare le performance è costruire un'architettura **special purpose** che ci permetta di effettuare le operazioni matriciali nel modo più efficente possibile. Google infatti ha progettato un processore matriciale specializzato nell'elaborazione di reti neurali. Essendo il compito principale della TPU l'elaborazione di matrici essa è costituita da migliaia di moltiplicatori e sommatori connessi direttamente tra di loro in modo da costituire una grande matrice fisica di tali operatori.Tale struttura è chiamata **systolic array**. La TPU è costituita da uno o più systolic array ognuno dei quali può aggregare fino a **32768 ALU** all'interno di un singolo processore. Inizialmente la TPU carica tutti i parametri e i dati dalla memoria nella matrice di moltiplicatori e sommatori. Man mano che viene eseguita ogni moltiplicazione, il risultato verrà passato ai moltiplicatori successivi effettuando contemporaneamente la somma. Quindi l'output sarà dato  dalla somma di tutti i risultati di moltiplicazione tra dati e i parametri. Dunque durante l'intero processo di calcoli e passaggi di dati, non è necessario **alcun accesso alla memoria**.
Questo è il motivo per cui la TPU può raggiungere un elevato throughput computazionale sui calcoli della rete neurale con un consumo di energia molto inferiore.
<br> <br><br>
![Esempio TPU](https://qph.fs.quoracdn.net/main-qimg-9ecde3fc6d69116db89aacd83bdf15e5) <p>__Fig 2.6__: Esempio di calcolo di una TPU su una rete neurale

## 2.2 CPU vs GPU vs TPU
Facendo un confronto tra le tre architetture descritte in precedenza è possibile notare delle differenze

<br><br><br><br>


### Architettura della memoria



![Differenze system memory archtecture](https://iq.opengenus.org/content/images/2018/11/cgt_1.jpg)


### Primitive computazionali

![Differenza di dati CPU , GPU, TPU](https://iq.opengenus.org/content/images/2018/11/cgt_2.jpg) <p> __Fig 1.2__:Primitive computazionali </p>

* CPU: 1 X 1 data unit 
* GPU: 1 X N data unit
* TPU: N X N data unit

### Performance

Comparando il numero di operazioni per cycle abbiamo visto che

<table><tbody><td></td></td><td>Operations per cycle</td></tr><tr><td>CPU</td><td>a few</td></tr><tr><td>GPU</td><td>tens of thousands</td></tr><tr><td>TPU</td><td>hundreds of thousands, up to 128K</td></tr></tbody></table>




