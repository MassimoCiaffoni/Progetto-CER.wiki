# 4 TPU instruction set

Il concetto dietro alle architetture **DSA** è quello di abbassare al minimo le risorse superflue che unarchitettura classica multi-Pourpose userebbe. L'efficienza di un'architettura è misurabile dal'energia che un processore dissipa durante l'istruzione: in Fig. 4.1 è mostrato come l'operazione di somma su un'architettura classica richieda molte risorse per la fase di fetch rispetto ad un'architettura specializzata come la TPU

![confronto tra operazioni di add](https://github.com/MassimoCiaffoni/Progetto-CER/blob/master/immagini/confronto-operazione-add.png)<p> __Fig 4.1__: confronto dell'efficenza dell'operazione di add tra CPU e TPU (non in scala)</p><br>

La TPU utilizza un set di tipo CISC, questo permette l'implementazione di istruzioni ad alto livello che completano vari task complessi anche con singole istruzioni, come il calcolo di moltiplicazione e di somma contemporaneamente.<br>
La TPU ha la particolarità di di non avere ne il program counter, ne le istruzioni di branch, queste sono inviate direttamente dall'host tramite il bus PCIe. Il valore di cicli clock per istruzioni (CPI) delle istruzioni tipicamente si assesta a 10-20.<br><br>
Le istruzioni di quest'architettura sono una dozzina, le 5 principali sono:<br>
* **Read_Host_Memory:**  legge I dati dalla memoria della CPU nella e li inserisce nella **United Buffer (UB)**<br>
* **Read_Weights:** legge I pesi dalla **Weight Memory** per inserirli nella **Weight FIFO** come input della **Matrix unit**<br>
* **MatrixMultiply/Convolve:** manda il segnale alla **MMU** di performare una moltiplicazione tra matrici/vettori o elementi, o una commutazione dall' **UB** all'accumulatore.<br>
L'operazione matriciale prende un input di dimensioni variabili di dimensioni B*256, questo viene moltiplicato per un input da 256x256 valori costante, e produce come output una seconda variabile di dimensioni B*256; questa operazione impiega B cicli pipelined per essere completata.<br> 
Per esempio se in input avessimo 4 vettori di 256 elementi, il valore di B è 4, quindi ci vorrebbero 4 clock per completare l'operazione <br>
* **Activate:** performa la funzione non lineare del neurone artificiale, con l'opzione di utilizzare la funzione di Smigud, ReLU, tanh… I suoi input sono gli Accumulatori, e l'output va all'UB<br>
* **Write_Host_Memory:** scrive I dati dall'UB alla memoria CPU dell'host.<br><br>

Le altre istruzioni sono operazioni di lettura/scrittura nell'host, il settaggio delle configurazioni, due versioni di sincronizzazione host interrupt, debug-tag, nop, halt.<br>
L'obbiettivo è quello di creare un'interfaccia tra TPU e CPU minimizzando le interazioni tra loro, mantenendo una certa flessibilità per effettuare le operazioni dei vari tipi di DNN.<br><br>
Un esempio importante è l'istruzione di MatrixMultiply, la sua struttura è composta da 12 bytes:<br>
* **3 bytes** sono gli indirizzi dell'UB<br>
* **2 bytes** indirizzi degli accumulatori<br>
* **4 bytes** la lunghezza ??<br>
* il resto sono **opcode** e **flag**<br><br>