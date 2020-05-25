# 1 Introduzione 

## 1.1 Che cosa è una TPU

Una Tensor Processor Unit (TPU) è un accelleratore IA sviluppato da Google specializzato nel risolvere problemi di deep learning. Essa è costituita da un circuito ASIC (application specific integreted circuit), un circuito integrato special purpose progettato per la risoluzione e accelerazione di compiti di intelligenza artificiale. La specificità  della progettazione degli ASIC, focalizzata sulla risoluzione di un unico problema, consente di raggiungere delle prestazioni in termini di velocità  di processamento e consumo elettrico difficilmente ottenibili con l’uso di soluzioni più generiche (general purpose).
 ![Fig 1.0 Google Cloud TPU](https://miro.medium.com/proxy/1*0vvNdP5vhsAy2RXeBblQog.png) <p> __Fig 1.0__: Google Cloud TPU <p>



## 1.2 Why TPU?

Per comprendere il funzionamento delle TPU dobbiamo capire che cos'è il deep learning e le reti neurali. Il deep-learning è una sotto-branca del machine learning che rappresenta e trasforma i dati attraverso l'utilizzo di layer successivi, con rappresentazioni sempre più significative. Nel deep learning queste rappresentazioni a layer sono apprese (quasi sempre) tramite modelli matematici chiamati reti neurali. Le reti neurali permettono di trasformare i dati andando ad effettuare delle operazioni su dei tensori. Ogni neurone della rete neurale effettua delle operazioni che possiamo riassumere in questo modo:
* Moltiplico un dato di input (x) con un peso (w) 
* Sommo i risultati dei neuroni in modo da rappresentare lo stato dei neuroni in un singolo valore
* Applico una funzione di attivazione (f) per modulare l'attività dei miei neuroni artificiali
 ![fig 1.1 Operazioni di una rete neurale](https://storage.googleapis.com/gweb-cloudblog-publish/original_images/Calculations_in_Neural_Networkgh5w.GIF) <p> __Fig 1.1__:Operazioni di una rete neurale </p>

Queste semplici operazioni matematiche possono essere effettuate sia tramite CPU che tramite GPU:

### CPU

La CPU è una macchina scalare, dunque processa le istruzioni uno step alla volta. Nonostante la CPU possa avere una velocità di clock dell'ordine dei GHz e sia possibile effettuare le operazioni in parallelo grazie alle tecniche di pipeline, il tempo di esecuzione di operazioni matriciali è ancora molto alto. È comunque possibile utilizzare la CPU per effettuare operazioni su un numero limitato di dati.

### GPU
Un modo effettivo per aumentare le performance di operazioni matriciali è attraverso l'utilizzo di macchine vettoriali come le GPU. Le GPU permettono di effettuare migliaia di operazioni per clock cycle grazie all'uso di diversi core....


### TPU 

Le operazioni sui dati di una rete neurale sono solitamente operazioni matriciali. Dunque un ulteriore modo per aumentare le performance è costruire una macchina matriciale per effettuare tali operazioni. La TPU infatti è costituita da un MXU (matrix unit) la quale permette di processare fino a centinaia di migliaia di operazioni in un singolo clock cycle.


Dunque andando ad elencare le primitive computazionali delle CPU , GPU e TPU abbiamo:


![Differenza di dati CPU , GPU, TPU](https://iq.opengenus.org/content/images/2018/11/cgt_2.jpg)

* CPU: 1 X 1 data unit
* GPU: 1 X N data unit
* TPU: N X N data unit





