# 1 Introduzione: machine learning
Il **Machine Learning** è una branca dell'**intelligenza artificiale**, e rappresenta un nuovo modo di affrontare i problemi informatici rispetto alla programmazione tradizionale.
L'approccio di un problema con la programmazione tradizionale consiste nel creare un algoritmo che prende dei dati di input e tramite la computazione e l'elaborazione di questi dati li trasforma e li restituisce in output.

<br><br>
![classic programming](https://github.com/MassimoCiaffoni/Progetto-CER/blob/master/immagini/classic-programming.jpg)<p> __Fig 1.1__: approccio programmazione classica </p><br><br>

Con un'approccio orientato al Machine Learning questo concetto si ribalta, il programmatore costruisce un modello che verrà allenato (**training**) da un dataset costituito da alcuni input di prova (**features**) e degli output (**labels**). Una volta completata la fase di training, il modello sarà in grado di fare delle predizioni riguardanti dei dati che non ha mai visto. <br><br>

![Machine Learning](https://github.com/MassimoCiaffoni/Progetto-CER/blob/master/immagini/machine-learning1.jpg)<p> __Fig 1.2__: approccio Machine Learning </p><br><br>

## 1.1 L'importanza della computazione
Per addestrare in maniera efficace un modello abbiamo bisogno di un **dataset molto grande**, sul quale vengono effettuate una quantità importante di operazioni matriciali. 
Un esempio classico di questo tipo di computazione è la **moltiplicazione tra matrici**. <br><br>
![2x2 matrix multiplication](https://miro.medium.com/max/1296/1*umH-qhj3j1Z1k35uBkXM8g.png)<p> __Fig 1.3__: moltiplicazione tra matrici </p><br>
Il prodotto di due matrici n × n effettuato implementando la definizione richiede **n^3** moltiplicazioni.
La situazione migliora leggermente applicando l'[algoritmo di Strassen](https://en.wikipedia.org/wiki/Strassen_algorithm) richiedendo ![n^(2.8064)](https://wikimedia.org/api/rest_v1/media/math/render/svg/2d4b351b07b7e3230ceb7a964a01d227589a2744) prodotti, ma considerando la quantità di queste operazioni e la grandezza dei dataset di un problema ML (nell'ordine dei milioni), viene da se che la potenza computazionale in gioco non è banale.
Un esempio concreto di computazione in un macchina ML sono le operazioni che sono dietro un modello di **Deep Learning**
<br><br><br><br>

## 1.2 Deep learning
Il **deep-learning** è una sotto-branca del Machine Learning che rappresenta e trasforma i dati attraverso l'utilizzo di layer successivi, con rappresentazioni sempre più significative. Questi layer imitano il modello di un **neurone biologico** e sono alla base dell'apprendimento di un modello ML.

![neural network](https://miro.medium.com/max/1400/1*yGMk1GSKKbyKr_cMarlWnA.jpeg)<p> __Fig 1.4__: Esempio Rete Neurale </p><br><br>

In Fig 1.4 la rappresentazione grafica di una **rete neurale**, per comprendere meglio il funzionamento di questa prendiamo un esempio molto più semplice:

![neural network simlple example](https://miro.medium.com/max/1400/1*aXK8cx57gGpTSStPSv5kqw.jpeg)<p> __Fig 1.5__: dettaglio Rete Neurale </p><br><br>

In Fig 1.5 viene mostrata in dettaglio la logica che c'è dietro il singolo **neurone**, formato da un input ed il proprio output.
Matematicamente le operazioni svolte dal neurone sono semplici funzioni con un ingresso ed un'uscita, come mostrato in Fig 1.6:

![neural network simple logic example](https://miro.medium.com/max/1400/1*pbtFUSaW7UKrGgg-jbARxw.jpeg)<p> __Fig 1.6__: Logica matematica di un neurone </p><br><br>

* **X** è l'input, che può essere un elemento del dataset o un uscita di un layer precedente
* **B1** è il peso, questo ci dice quanto il parametro in input "pesa" sulla predizione in uscita
* **B0** è il bias, ogni neurone ha il proprio bias, e indica quanto "pesa" il neurone rispetto a tutti gli altri nella network
* **la funzione in blu** è la [funzione di Smigud](https://en.wikipedia.org/wiki/Sigmoid_function), che è la nostra funzione di attivazione
<br><br><br><br>
### 1.2.1 Computazione nel Deep Learning
Abbiamo mostrato le basi di funzionamento di una rete neurale, ora vediamo nel dettaglio la **computazione** che un neurone effettua in una rete:

![dataflow rete neurale](https://miro.medium.com/max/800/1*_v7REW2VWoVsob9HS7kMFw.gif)<p> __Fig 1.7__: DataFlow di una rete neurale </p><br><br>

L'animazione in Fig 1.7 rappresenta il **flow delle oprerazioni** che effettua un modello ML costituito da 3 input e un layer da 2 neuroni: Questa sequenza di **moltiplicazioni ed addizioni** possono essere effettuate attraverso **moltiplicazioni matriciali**.
Data la sua natura sequenziale, una **cpu** dovrà effettuare una quantità di calcoli e di accessi in memoria molto elevata; se avessimo a disposizione un architettura che lavora a livello matriciale e non con singole operazioni potremmo eseguire questo task in maniera molto più **efficiente**.<br>
La Fig. 1.8 mostra un esempio molto semplificato di un algoritmo ML applicato alla **computer vision**: diamo in input un'immagine, dove ogni gruppo di 4 pixel vengono moltiplicati per 4 pesi, ed in output viene restituita una matrice di feature bidimensionale. Questo esempio mostra di nuovo l'importanza di effettuare in maniera efficiente prodotti matriciali.<br><br>
![matrix computation in computer vision](https://github.com/MassimoCiaffoni/Progetto-CER/blob/master/immagini/calcolo-matriciale-deep-learning.PNG)<p> __Fig 1.8__: Computazione matriciale in Computer Vision </p><br><br>
Un altro esempio che mostra l'importanza di avere una capacità di calcolo efficiente lo possiamo trovare osservando la grande quantità di neuroni e layers nella rete neurale utilizzata per risolvere il task [BipedalWalker-v2](https://gym.openai.com/envs/BipedalWalkerHardcore-v2/). 
![very big neural network](https://1.bp.blogspot.com/-tiQpdUlaRgw/XWfqggww6GI/AAAAAAAAEmE/42XO7B9zsu4728qp3M-39JG-F9pbSf4OwCLcBGAs/s1600/unnamed.png)<p> __Fig 1.9__: rete neurale BipedalWalker-v2 </p>