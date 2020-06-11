# 5 TPU Performance and Test
![google colab](https://github.com/MassimoCiaffoni/Progetto-CER/blob/master/immagini/colab_ico.png)

## TPU Test with Google Colab 
[Colab](https://colab.research.google.com/) è una piattaforma per sviluppatori creata da Google per scrivere ed eseguire codice Python direttamente sul Cloud, sfruttando la potenza di calcolo fornita da Google in maniera gratuita ([ovviamente con qualche restrinzione](https://colab.research.google.com/signup)).<br>
Innanzitutto i codici sono scritti all'interno di documenti particolari detti **Jupyter Notebook**: questi permettono di suddividere il nostro codice in celle, ognuna delle quali può contenere anche del testo informativo, eventualmente formattato in Markdown.<br>
L'utilizzo di questa piattaforma è molto popolare tra gli sviluppatori di algoritmi di machine learning perchè con questo sistema è possibile sfruttare la grande quantità di computazione messa a disposizione dai server cloud Google con un'interfaccia semplice ed user friendly, il che lo rende molto popolare tra chi è alle prime armi con il ML.

## TPU benchmark
Durante il l'esecuzione di codice all'interno dei notebook possiamo sfruttare di diversi tipi di accellerazione Hardware messa a disposizione da Google: in ogni notebook se ci spostiamo nel menù Runtime->Change runtime type possiamo selezionare l'acceleratore che vogliamo sfruttare durante la prossima esecuzione del codice.<br>
gli acceleratori che possiamo selezionare sono:
* **None**: viene utilizzata solo la CPU, senza acceleratori HW
* **GPU**: sfrutteremo l'accellerazione di una GPU tra: Nvidia K80s, T4s, P4s e P100s
* **TPU**: unità Tensor Processor Unit messa a disposizione da Google
<br>
Nel test di benchmark messo a punto in questa repository sfrutteremo questa caratteristica utilizzando TensorFlow assieme a Keras per allenare una rete neurale basata sul dataset IMBb


### IMDb Dataset 
Il benchmark consiste nel training di una rete neurale sul famoso [IMDb Dataset](https://www.tensorflow.org/datasets/catalog/imdb_reviews): un insieme di 50.000 recensioni di film famosi catalogate come "positive" o "negative".<br>
Sono suddivise in 25.000 recensioni per l'addestramento e 25.000 per il testing, e ogni set è costituito da un 50% di recensioni negative e un 50% di recensioni positive.<br>
Il dataset è già preelaborato: le recensioni(sequenza di parole) sono state trasformate in sequenze di interi, dove ciascun intero simboleggia una specifica parola di un dizionario. Il codice seguente caricherà il dataset:

`from tensorflow.keras import imbd ` <br>
`(X_train, y_train), (X_test, y_test) = datasets.imdb.load_data(num_words=n_words)`

L'argomento _num_words_ indica il numero di parole che andremo ad analizzare nell' addestramento (nel nostro 10.000). Quindi le parole più rare saranno eliminate consentendoci di lavorare con dati vettoriali di dimensioni gestibili.

### Rete Neurale 
 La rete neurale utilizzata sarà costituita da diversi layers:

* [Embedding ](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Embedding)
* [Dropout](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dropout)
* [GlobalMaxPooling1D](https://www.tensorflow.org/api_docs/python/tf/keras/layers/GlobalMaxPool1D)
* [Dense](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dense)
* Un ulteriore layer di Dropout
* Un ultimo layer di Dense 


