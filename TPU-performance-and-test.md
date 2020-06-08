# 5 TPU Performance and Test




## TPU Test with Google Colab

### IMBD Dataset 
Lavoreremo su un [IMDB Dataset](https://www.tensorflow.org/datasets/catalog/imdb_reviews): un insieme di 50.000 recensioni molto polarizzate dell'Internet  Movie Database. Sono suddivise in 25.000 recensioni per l'addestramento e 25.000 per il testing, e ogni set è costituito da un 50% di recensioni negative e un 50% di recensioni positive. Il dataset è già preelaborato: le recensioni(sequenza di parole) sono state trasformate in sequenze di interi, dove ciascun intero simboleggia una specifica parola di un dizionario. Il codice seguente caricherà il dataset:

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


