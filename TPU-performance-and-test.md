# 5 TPU Performance and Test
![google colab](https://github.com/MassimoCiaffoni/Progetto-CER/blob/master/immagini/colab_ico.png)<br>
Per confermare quanto detto in questa relazione, abbiamo messo a punto un benchmark che può essere eseguito direttamente online su google collab.<br>
[IMDb dataset benchmark.ipynb](https://colab.research.google.com/github/MassimoCiaffoni/Progetto-CER/blob/master/IMDb_dataset_benchmark.ipynb)
## 5.1 TPU Test with Google Colab 
[Colab](https://colab.research.google.com/) è una piattaforma per sviluppatori creata da Google per scrivere ed eseguire codice Python direttamente sul Cloud, sfruttando la potenza di calcolo fornita da Google in maniera gratuita ([ovviamente con qualche restrinzione](https://colab.research.google.com/signup)).<br>
Innanzitutto i codici sono scritti all'interno di documenti particolari detti **Jupyter Notebook**: questi permettono di suddividere il nostro codice in celle, ognuna delle quali può contenere anche del testo informativo, eventualmente formattato in Markdown.<br>
L'utilizzo di questa piattaforma è molto popolare tra gli sviluppatori di algoritmi di machine learning perchè con questo sistema è possibile sfruttare la grande quantità di computazione messa a disposizione dai server cloud Google con un'interfaccia **semplice ed user friendly**, il che lo rende molto popolare tra chi è alle prime armi con il ML.

## 5.2 TPU benchmark
Durante l'esecuzione di codice all'interno dei notebook possiamo sfruttare diversi tipi di accelerazione Hardware messa a disposizione da Google: in ogni notebook spostandoci nel menù **Runtime->Change runtime type** possiamo selezionare l'acceleratore che vogliamo utilizzare durante la prossima esecuzione del codice.<br>
Gli acceleratori che possiamo selezionare sono:
* **None**: viene utilizzata solo la CPU, senza acceleratori HW
* **GPU**: sfrutteremo l'accelerazione di una GPU tra: Nvidia K80s, T4s, P4s e P100s
* **TPU**: unità Tensor Processor Unit messa a disposizione da Google
<br>
Nel test di benchmark messo a punto in questa repository sfrutteremo questa caratteristica utilizzando TensorFlow assieme a Keras per allenare una rete neurale basata sul dataset IMBb


### 5.2.1 IMDb Dataset 
<p align="center">
<img src="https://github.com/MassimoCiaffoni/Progetto-CER/blob/master/immagini/imdb_dev.PNG" width="400"></p><br>
Il benchmark consiste nel training di una rete neurale sul famoso [IMDb Dataset](https://www.tensorflow.org/datasets/catalog/imdb_reviews): un insieme di **50.000 recensioni** di film famosi catalogate come **"positive" o "negative"**.<br>
Sono suddivise in 25.000 recensioni per l'addestramento e 25.000 per il testing, e ogni set è costituito da un 50% di recensioni negative e un 50% di recensioni positive.<br>
Il dataset è già pre elaborato: le recensioni(sequenza di parole) sono state trasformate in sequenze di interi, dove ciascun intero simboleggia una specifica parola di un dizionario. Il codice seguente caricherà il dataset:

`from tensorflow.keras import imbd ` <br>
`(X_train, y_train), (X_test, y_test) = datasets.imdb.load_data(num_words=n_words)`

L'argomento _num_words_ indica il numero di parole che andremo ad analizzare nell' addestramento. In questo modo le parole più rare saranno eliminate consentendoci di lavorare con dati vettoriali di dimensioni gestibili.

### 5.2.2 Rete Neurale 
 La rete neurale utilizzata sarà costituita da diversi layers:

* [Embedding ](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Embedding)
* [Dropout](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dropout)
* [GlobalMaxPooling1D](https://www.tensorflow.org/api_docs/python/tf/keras/layers/GlobalMaxPool1D)
* [Dense](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dense)
* Un ulteriore layer di Dropout
* Un ultimo layer di Dense 

### 5.2.3 Hardware detection
Per utilizzare in maniera efficace l'hardware a disposizione abbiamo bisogno che il sistema riconosca l'architettura che sta eseguendo il codice in quel momento, ed utilizzare delle "strategie" diverse.<br>
`tf.distribute.Strategy` è una [API di TensorFlow](https://www.tensorflow.org/guide/distributed_training) che permette di distribuire il tranining su diverse GPU o su una macchina TPU con il minimo intervento da parte del programmatore.<br>
Le strategie che sono state utilizzate per ogni architettura sono:
* **CPU->** `tf.distribute.get_strategy()` ritorna la strategia che è caricata al momento, nel caso stessimo lavorando con la CPU ritornerà la strategia default **single-replica**
* **GPU->** `tf.distribute.MirroredStrategy` supporta il training sincrono su GPU multiple. Ogni variabile del modello è replicata a specchio in tutte le GPU, ed insieme formano una varibile chiamata `MirroredVariable`. Le variabili specchiate sono mantenute aggiornate tra di lori tramite degli efficienti algoritmi **all-reduce**, che riducono l'overhead dovuto alla sincronizzazione.
* **TPU->** `tf.distribute.experimental.TPUStrategy` come per la MirroredStrategy, questa strategia implementa un training distribuito e sincrono, ovviamente ottimizzata per lavorare sotto un'architettura TPU.<br>
Prima di istanziare una strategia TPU dobbiamo prima localizzare l'architettura con `TPUClusterResolver`, e connetterci ad essa.<br>
Un esempio di inizializzazione di una TPU strategy potrebbe essere:<br>
`cluster_resolver = tf.distribute.cluster_resolver.TPUClusterResolver(tpu=tpu_address)
 tf.config.experimental_connect_to_cluster(cluster_resolver)
 tf.tpu.experimental.initialize_tpu_system(cluster_resolver)
 tpu_strategy = tf.distribute.experimental.TPUStrategy(cluster_resolver)`

### 5.2.4 Keras
<p align="center">
<img src="https://github.com/MassimoCiaffoni/Progetto-CER/blob/master/immagini/keras.PNG" width="400"></p><br>
Per poter effettuare il training sul nostro dataset abbiamo utilizzato le funzioni messe a disposizione dal <a href="https://keras.io/about/">framework Keras</a> .<br>

* `model.compile` viene utilizzata per configurare il modello andando a specificare la funzione di perdita, l'ottimizzazione e le metriche.
* `model.fit` è utilizzato per effettuare il training del modello di rete specificando i dati di test e valutazione, il numero di epoche con cui addestrare il modello (cioè il numero di iterazioni su tutti i dati x e y forniti), e il batch_size.
* `model.evaluate` Restituisce il valore di perdita e i valori delle metriche per il modello addestrato<br><br>
### 5.2.5 Modello
Il modello costruito per il nostro benchmark presenta le seguenti caratteristiche:<br>
* `max_len = 200` Lunghezza massima delle sequenze durante il training ([keras.preprocessing.sequence.pad_sequences](https://www.tensorflow.org/api_docs/python/tf/keras/preprocessing/sequence/pad_sequences)).
* `n_words = 10000` Le parole sono catalogate e ordinate con il numero di volte in cui vengono utilizzate. Se questo valore viene specificato verranno mantenute solo le prime n_words, le altre saranno ignorate ([imdb.load_data](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/imdb/load_data)).
* `dim_embedding = 256` dimensione massima del [dense embedding](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Embedding).
### 5.2.6 training
Per il training del nostro modello i valori di epochs e batch size sono rispettivamente:
* `EPOCHS = 20`  Numero di epoche per allenare il modello
* `BATCH_SIZE = 2` Numero di campioni per update del gradiente <br> maggiori informazioni nella [documentazione keras.model](https://www.tensorflow.org/api_docs/python/tf/keras/Model#fit)
<br>

## 5.3 Risultati
I risultati sono stati ottenuti facendo il training del modello descritto precedentemente.<br>
Le istruzioni per la selezione dell'acceleratore hardware sono scritte all'interno del codice.<br> 
I parametri utilizzati per effettuare il benchmark:<br>
`max_len = 200`<br>
`n_words = 10000`<br>
`dim_embedding = 256`<br>
`EPOCHS = 20`<br>
`BATCH_SIZE = 2`<br>
Il benchmark si basa sulla durata complessiva del training, poichè l'acceleratore che impiega meno tempo è quello computazionalmente più efficace.
### 5.3.1 TPU 
Complessivamente il training della TPU ha impiegato all'incirca 1h e 10 minuti.
![](https://i.ibb.co/d2NbsVH/TPU-test.png) <p>**Fig 5.1:** Risultati del test sulla TPU




### 5.3.2 GPU
Il training della GPU invece ha impiegato 1h e 35 minuti.
![](https://i.ibb.co/2y7RDZ0/GPU-Test.jpg) <p> **Fig 5.2:** Risultati del test sulla GPU


### 5.3.3 CPU 
Il training della CPU non è stato completato perchè avrebbe impiegato troppo tempo, ma dai primi risultati delle prime epoche, possiamo dedurre che avrebbe impiegato all'incirca 2 ore
![](https://github.com/MassimoCiaffoni/Progetto-CER/blob/master/immagini/cpu-bench-result.PNG) <p> **Fig 5.3:** Risultati del test sulla CPU

## 5.4 Conclusioni
Nonostante il nostro dataset e il modello usato non siano ottimali per essere elaborati da una TPU, possiamo notare un notevole speed up da parte della TPU, rispetto sia a quanto ottenuto dalla  GPU (**+33%** speed up) che dalla CPU(**+70%** speed up).<br><br>
Un modo per m**igliorare ancora lo speed up** della TPU potrebbe essere quello di seguire le [linee guida di Google](https://cloud.google.com/tpu/docs/performance-guide) dove vengono consigliati diversi accorgimenti da tenere per ottimizzare il carico di lavoro per la TPU. Ad esempio utilizzando `BATCH_SIZE = 1024` l**e performance della TPU migliorano del 133% rispetto alla GPU e del 666% rispetto alla CPU.**<br><br>
[Altri test](https://towardsdatascience.com/when-to-use-cpus-vs-gpus-vs-tpus-in-a-kaggle-competition-9af708a8c3eb) mostrano come l'utilizzo della TPU porti ad un miglioramento delle performance ancora maggiore se il codice è particolarmente ottimizzato.<br>
***
L'implementazione di un'architettura **TPU quindi è molto conveniente in certe occasioni**, ma bisogna sempre prestare **molta attenzione all'ottimizzazione del codice e del modello che stiamo allenando**.