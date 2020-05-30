# 4 TPU instruction set

Il concetto dietro alle architetture **DSA** è quello di ridurre al minimo le risorse superflue che un'architettura classica multi-purpose userebbe. L'efficienza di un'architettura è misurabile dal'energia che un processore dissipa durante l'istruzione:ad esempio in Fig. 4.1 è mostrato come l'operazione di somma su un'architettura classica richieda molte risorse per la fase di fetch rispetto ad un'architettura specializzata come la TPU.

![confronto tra operazioni di add](https://github.com/MassimoCiaffoni/Progetto-CER/blob/master/immagini/confronto-operazione-add.png)<p> __Fig 4.1__: confronto dell'efficenza dell'operazione di add tra CPU e TPU (non in scala)</p><br>

La maggior parte delle CPU moderne è fortemente influenzata dallo stile di progettazione RISC (Reduced Instruction Set Computer). Con un' architettura RISC, l'obiettivo è definire semplici istruzioni (ad es. load, store, add) che sono comunemente utilizzate dalla maggior parte delle applicazioni e quindi eseguire tali istruzioni il più rapidamente possibile.La TPU invece utilizza un set di tipo CISC (Complex Instruction Set Computer), il quale permette l'implementazione di istruzioni ad alto livello che completano  vari task complessi anche con singole istruzioni, come il calcolo di moltiplicazione e di somma contemporaneamente.<br>
La TPU ha la particolarità di di non avere né il program counter, né le istruzioni di branch; queste sono inviate direttamente dall'host tramite il bus PCIe. Generalmente il valore dei cicli di clock per istruzioni (CPI) delle istruzioni tipicamente si assesta a 10-20.<br><br>
Le istruzioni di quest'architettura sono una dozzina, le 5 principali sono:<br>
* **Read_Host_Memory:**  Legge i dati dalla memoria della CPU  e li inserisce nella **United Buffer (UB)**<br>
* **Read_Weights:** Legge i pesi dalla **Weight Memory** per inserirli nella **Weight FIFO** come input della **Matrix Unit(MXU)**<br>
* **MatrixMultiply/Convolve:** manda il segnale alla **MXU** di effettuare una moltiplicazione tra matrici/vettori o elementi, o una commutazione dall' **UB** all'accumulatore.<br>
L'operazione matriciale prende un input di dimensioni variabili pari a Bx256 ; questo viene moltiplicato per un'altro input da 256x256 valori costanti , e produce come output una seconda variabile di dimensioni Bx256; questa operazione impiega B cicli pipelined per essere completata.<br> 
Per esempio se in input avessimo 4 vettori di 256 elementi, il valore di B è 4, quindi ci vorrebbero 4 clock cycles per completare l'operazione <br>
* **Activate:** Effettua la funzione non lineare del neurone artificiale, con l'opzione di utilizzare la funzione di Smigud, ReLU, tanh… I suoi input sono gli Accumulatori, mentre l'output è inviato all'UB<br>
* **Write_Host_Memory:** Scrive i dati dall'UB alla memoria CPU dell'host.<br><br>

Le altre istruzioni sono operazioni di lettura/scrittura nell'host, il settaggio delle configurazioni, due versioni di sincronizzazione host interrupt, debug-tag, nop, halt.<br>
L'obbiettivo è quello di creare un'interfaccia tra TPU e CPU minimizzando le interazioni tra loro, mantenendo una certa flessibilità per effettuare le operazioni dei vari tipi di DNN.<br><br>
Un esempio importante è l'istruzione di MatrixMultiply, la sua struttura è composta da 12 bytes:<br>
* **3 bytes** sono gli indirizzi dell'UB<br>
* **2 bytes** indirizzi degli accumulatori<br>
* **4 bytes** la lunghezza ??<br>
* il resto sono **opcode** e **flag**<br><br>