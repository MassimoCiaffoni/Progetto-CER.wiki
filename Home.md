# Welcome to the Progetto-CER wiki!<br>

Questa è la wiki del progetto del corso di **CALCOLATORI ELETTRONICI E RETI DI CALCOLATORI A.A. 2019/2020**<br>
Lo scopo del progetto è quello di descrivere le principali caratteristiche e funzionalità di una **TPU** (Tensor Processing Unit), sviluppata da Google per accellerare il workload delle applicazioni di **Machine Learning**.<br>

Nella wiki abbiamo sviluppato la ricerca dal punto di vista teorico, mentre nella repository abbiamo steso un semplice codice di benchmark per confrontare le prestazioni tra TPU GPU e CPU nel training di una rete neurale sul dataset IMDb.
<br><br>
![TPU v3](https://storage.googleapis.com/kaggle-media/tpu/tpuv3angle.jpg)
***

## Indice

* [1 Introduzione al ML](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/Introduzione): Breve introduzione al ML in modo da inquadrare il campo di utilizzo di una TPU
  * [1.1 L'importanza della computazione](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/Introduzione#11-limportanza-della-computazione)
  * [1.2 Deep learning](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/Introduzione#12-deep-learning)
    * [1.2.1 computazione nella Deep Learning](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/Introduzione#121-computazione-nella-deep-learning)
* [2 Introduzione TPU](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/Introduzione-alla-TPU): Introduzione alla TPU e al suo utilizzo
  * [2.1 What is a TPU?](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/Introduzione-alla-TPU#2-introduzione-alla-tpu)
  * [2.2 Why TPU?](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/Introduzione-alla-TPU#21-why-tpu)
    * [2.2.1 CPU](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/Introduzione-alla-TPU#211-cpu)
    * [2.2.2 GPU](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/Introduzione-alla-TPU#212-gpu)
    * [2.2.3 TPU](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/Introduzione-alla-TPU#213-tpu)
* [3 TPU Architecture](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Architecture): Descrizione delle varie architetture hardware/software delle TPU
  * [3.1 Cloud TPU](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Architecture#31-cloud-tpu)
    * [3.1.1 TPU configurations](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Architecture#311-tpu-configurations)
    * [3.1.2 TPU versions](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Architecture#312-tpu-versions)
  * [3.2 Software Architecture](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Architecture#32-software-architecture)
  * [3.3 Hardware Architecture](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Architecture#33-hardware-architecture)
    * [3.3.1 systolic array](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Architecture#331-systolic-array)
* [4 TPU instruction set](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-instruction-set): Focus sull'instruction set e il formato dei dati che utilizza una architettura TPU
  * [4.1 Bfloat16](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-instruction-set#41-bfloat16)
* [5 TPU Performance and Test](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test): Informazioni sul benchmark che abbiamo svolto per validare la predizione delle prestazioni che sono state discusse
  * [5.1 TPU Test with Google Colab](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#51-tpu-test-with-google-colab)
  * [5.2 TPU Benchmark](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#52-tpu-benchmark)
     * [5.2.1 IMBD Dataset](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#521-imdb-dataset)
     * [5.2.2 Rete Neurale](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#522-rete-neurale)
     * [5.2.3 Hardware detection](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#523-hardware-detection)
     * [5.2.4 Keras](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#524-keras)
     * [5.2.5 Modello](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#525-modello)
     * [5.2.6 Training](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#526-training)
  * [5.3 Risultati](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#53-risultati)
     * [5.3.1 TPU](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#531-tpu)
     * [5.3.2 GPU](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#532-gpu)
     * [5.3.3 CPU](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#533-cpu)
  * [5.4 Conclusioni](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/TPU-Performance-and-Test#54-conclusioni)
  
  
* [Bibliografia](https://github.com/MassimoCiaffoni/Progetto-CER/wiki/Bibliografia)
<br><br>
***

## Glossario

* **DSA (Domain-specific architectures):** processore special purpose progettato per particolari domini di applicazione. Si basa sulla computazione di altri processori per gestire la computazione all’infuori del suo dominio<br>
* **ASIC ([Application Specific Integrated Circuit](https://en.wikipedia.org/wiki/Application-specific_integrated_circuit)):** circuito integrato special purpose progettato per la risoluzione e accellerazione di particolari domini di applicazione<br>
* **ML ([Machine Learning](https://en.wikipedia.org/wiki/Machine_learning)):** un programma o un sistema che costruisce un modello predittivo dato in input dei dati <br>
* **DL ([Deep Learning](https://en.wikipedia.org/wiki/Deep_learning)):** un tipo di rete neurale che contiene dei layer multipli
* **ALU ([Aritmetic Logic Unit](https://en.wikipedia.org/wiki/ALU)):** componente fondamentale di un processore la quale gestisce l’esecuzione di operazioni aritmetico logiche
* **MXU ([Matrix Unit](https://en.wikipedia.org/wiki/Matrix_unit)):** un’array sistolico composto da 128 x 128 unità aritmetiche che effettuano operazioni di moltiplicazione ed addizione per applicazioni matriciali
* **HBM ([High Bandwidth Memory](https://en.wikipedia.org/wiki/High_Bandwidth_Memory)):** un tipo di interfaccia di memoria RAM a grande ampiezza di banda
* **UB (united buffer):** una memoria da 24 MiB che contiene le attivazioni. È stata creata per evitare gli utilizzi inutili della DRAM durante il funzionamento del DNN<br>
* **gRPC ([Google Remote Procedure Calls](https://en.wikipedia.org/wiki/GRPC)):** un protocollo per le chiamate di procedure remote open source sviluppato da Google. Utilizza il protocollo network HTTP/2.
