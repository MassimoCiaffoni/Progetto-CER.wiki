# 4 TPU instruction set

Il concetto dietro alle architetture **DSA** è quello di ridurre al minimo le risorse superflue che un'architettura classica multi-purpose userebbe. **L'efficienza di un'architettura è misurabile dal'energia** che un processore utilizza durante l'istruzione: ad esempio in Fig. 4.1 è mostrato come l'operazione di somma su un'architettura classica richieda molte risorse per la fase di fetch rispetto ad un'architettura specializzata come la TPU.

![confronto tra operazioni di add](https://github.com/MassimoCiaffoni/Progetto-CER/blob/master/immagini/confronto-operazione-add.png)<p> __Fig 4.1__: confronto dell'efficenza dell'operazione di add tra CPU e TPU (non in scala)</p><br>

La maggior parte delle CPU moderne è fortemente influenzata dallo stile di progettazione **RISC (Reduced Instruction Set Computer)**. L'obiettivo di un'architettura RISC è quello definire **istruzioni semplici** (ad es. load, store, add) che sono utilizzate più spesso e quindi eseguirle il più rapidamente possibile. La TPU invece utilizza un set di tipo **CISC (Complex Instruction Set Computer)**, il quale permette l'implementazione di istruzioni ad alto livello che completano **task più complessi** come il calcolo di moltiplicazione e di somma contemporaneamente.<br><br>
**La TPU ha la particolarità di di non avere né il program counter, né le istruzioni di branch:** queste sono inviate direttamente dall'host tramite il bus PCIe. Il valore dei cicli di clock per istruzioni (CPI) di una TPU si assesta a 10-20, molto superiore rispetto ai valori tipici di una CPU, che non superano la decina.<br><br>
Le istruzioni di quest'architettura sono una dozzina, le 5 principali sono:<br>
* **`Read_Host_Memory`**  Legge i dati dalla memoria della CPU  e li inserisce nell' **Unified Buffer (UB)**<br>
* **`Read_Weights`** Legge i pesi dalla **Weight Memory** per inserirli nella **Weight FIFO** come input della **Matrix Multiply Unit(MXU)**<br>
* **`MatrixMultiply/Convolve`** manda il segnale alla **MXU** di effettuare una moltiplicazione tra matrici/vettori o elementi, o una commutazione dall' **UB** all'Accumulatore.<br>
L'operazione matriciale prende un input di dimensioni variabili pari a Bx256 ; questo viene moltiplicato per un'altro input da 256x256 valori costanti , e produce come output una seconda variabile di dimensioni Bx256; questa operazione impiega B cicli pipelined per essere completata.<br> 
Per esempio se in input avessimo 4 vettori di 256 elementi, il valore di B è 4, quindi ci vorrebbero 4 clock cycles per completare l'operazione <br>
* **`Activate`** Effettua la funzione non lineare del neurone artificiale, con l'opzione di utilizzare una tra le funzioni di Smigud, ReLU, tanh… I suoi input sono gli Accumulatori, mentre l'output è inviato all'UB<br>
* **`Write_Host_Memory`** Scrive i dati dall'UB alla memoria CPU dell'host.<br><br>

Le altre istruzioni comprendono operazioni di **lettura/scrittura nell'host, il settaggio delle configurazioni, due versioni di sincronizzazione host interrupt, debug-tag, nop ed halt.**<br>
L'obbiettivo è quello di creare un'interfaccia tra TPU e CPU minimizzando le interazioni tra loro, mantenendo una certa flessibilità per effettuare operazioni sui vari tipi di DNN.<br><br>

L'istruzione `MatrixMultiply` è la più importante e rappresentativa tra le altre, la sua struttura è composta da 12 bytes:<br>
* **3 bytes** sono gli indirizzi dell'UB<br>
* **2 bytes** indirizzi degli accumulatori<br>
* **4 bytes** la lunghezza dei dati di input<br>
* il resto sono **opcode** e **flag**<br><br>

## 4.1 Bfloat16


il BFloat16 è un innovativo formato **16-bit floating point** dedicato alle applicazioni ML, il suo nome intero è **Brain Floating Point Format** e deriva da **Goole Brain**, un gruppo di ricercatori di IA dove l’idea prese forma.
è formato da:
* **1 bit** per il segno
* **8 bit** esponenziali
* **7 bit** di mantissa

Si differenzia dallo standard IEEE 16-bit float per le diverse dimensioni di esponente e mantissa, quest’ultimo infatti non è stato creato tenendo in conto le applicazioni di DL. In Fig 4.2 sono mostrati tre tipi di float:


![float16-bfloat16-float32](https://cloud.google.com/tpu/docs/images/bfloat16.png)<p> __Fig 4.2__: In ordine: bfloat16, FP32: IEEE single-precision, e FP16: IEEE half-precision.</p><br>

Il formato float16 ha 10 bit di mantissa, questo lo rende più preciso del formato bfloat16, ma quest’ultimo ha un **range dinamico** di gran lunga migliore, **lo stesso del float32**. Il **numero di esponenziali uguale al float32** fa in modo che i due formati gestiscano allo stesso modo gli **underflow**, **overflow**, e **NaN** (Not a Number); i numeri **denormali nel bfloat16 sono flushati a zero.**<br>
Un‘altra caratteristica è quella di poter rappresentare tutti gli interi nel range [-256,256], il che significa che **possiamo codificare un int8 senza perdere di accuratezza.**<br>
L’utilizzo del formato bfloat16 **dimezza la dimensione su silicio** della circuiteria del moltiplicatore rispetto a quello occupato dal float16 (grazie alla mantissa più piccola), e rispetto ad un moltiplicatore float32 le **dimensioni sono otto volte inferiori**. <br>
Dall’esperienza degli ingegneri Google si è scoperto che **le applicazioni DNN sono molto più soggette alla dimensione dell’esponente che dalla mantissa**, quindi si preferisce l’utilizzo del bfloat16: sia per le minori dimensioni su silicio, sia per un miglioramento dell’occupazione di memoria e delle prestazioni.<br><br>
Il comportamento che adottano solitamente le unità MXU è quello di **prendere come input il formato float32**, **convertirlo automaticamente in bfloat16**, ed effettuare iterazioni successive di moltiplicazioni per ottenere **all’uscita degli accumulatori dati in full-precision float32**; questo permette al modello di essere scritto in una precisione maggiore, senza la preoccupazione di dover convertire manualmente i formati.<br>
Oltre alla conversione automatica, c’è la possibilità di rappresentare manualmente i dati in bfloat16, questo comporta a due aspetti positivi:<br>
1. Salvare i valori in bfloat16 fa **risparmiare memoria sul chip**, in questo modo **8GB di memoria** per core **possono sembrare come 16GB** per core. Grazie a ciò  si riescono ad allenare modelli più grandi e con più input. Il vantaggio di questo approccio risiede anche nella **occupazione della memoria** da parte **del compilatore**, migliorando di fatto le performance per i modelli più grandi.<br>
2. Alcune operazioni potrebbero beneficiare della **minor occupazione di banda**: infatti salvare i risultati delle operazioni direttamente in bfloat16 riduce la quantità di dati trasferiti negli accumulatori, a vantaggio  della velocità. <br><br>

Di default il valore delle attivazioni, dei gradienti e dei pesi sono conservati in formato float32; nonostante sia comunque consigliato mantenere questa impostazione, utilizzare il formato bfloat16 per attivazioni e gradienti è considerato una pratica abbastanza sicura, facendo le dovute attenzioni.
La Fig. 4.3 mostra il miglioramento in performance del trainig con il bfloat16, che varia dal 5% al 32%<br>

![bfloat16 test](https://cloud.google.com/tpu/docs/images/mixed-precision-training-chart.png)<p> __Fig 4.3__: miglioramento prestazioni con bfloat16</p><br>

**In conclusione** possiamo usare questo nuovo formato bfloat16 **portando diversi vantaggi in termini di performance senza influire negativamente sull’accuratezza del modello**. Il supporto alla precisione mista dal software che mette a disposizione Google fa in modo che la conversione tra i vari formati sia quasi invisibile allo sviluppatore di modelli ML.

