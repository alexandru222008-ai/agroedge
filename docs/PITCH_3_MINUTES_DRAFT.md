# AgroEdge — 3-minute pitch draft

**Status:** Pre-results draft. Update the results and conclusion after the experiments; do not imply that planned experiments have already succeeded.

## English version

Hello. My project is called AgroEdge. It explores how offline artificial intelligence could support preliminary crop-leaf screening and help farmers organize field scouting.

A farmer may have many plants to inspect, and internet access in agricultural areas may be limited. My idea is to investigate whether a compact image-classification model can analyze a leaf photograph locally and provide a preliminary signal about which plants may need closer inspection.

I am comparing three convolutional neural network architectures: MobileNetV3-Small, ResNet18, and EfficientNet-B0. I use the PlantVillage image dataset. To reduce data leakage, the experiment preserves the leaf-grouped test partition and creates a group-aware validation split using leaf identifiers. Data augmentation is applied only to the training data.

The project evaluates accuracy and macro-F1, but performance is not the only goal. I also compare model size and CPU inference latency. The repository includes both dynamic quantization and an ONNX Runtime static INT8 post-training quantization experiment. The quantized models are evaluated on the same held-out test data so that any loss in classification quality can be measured.

AgroEdge also includes a prototype application with image upload, camera capture, local model selection, and a scouting log. Its economic calculator is designed for transparent scenarios using locally verified costs.

An important limitation is that PlantVillage images do not represent every crop variety, camera, lighting condition, or disease situation found in Moldovan fields. Therefore, AgroEdge is a preliminary screening aid, not a confirmed diagnosis or a pesticide recommendation. Local validation with independent samples and qualified expert labels is necessary.

After running the experiments, I will present the measured results, explain whether the hypotheses were supported, and discuss the limitations and next steps.

Thank you.

## Romanian version

Bună ziua. Proiectul meu se numește AgroEdge. Acesta explorează modul în care inteligența artificială, utilizată fără conexiune la internet, ar putea sprijini examinarea preliminară a frunzelor și organizarea activităților de monitorizare a culturilor agricole.

Un agricultor poate avea multe plante de verificat, iar accesul la internet în unele zone agricole poate fi limitat. Ideea proiectului este de a cerceta dacă un model compact de clasificare a imaginilor poate analiza local fotografia unei frunze și poate oferi un semnal preliminar privind plantele care necesită o examinare mai atentă.

Compar trei arhitecturi de rețele neuronale convoluționale: MobileNetV3-Small, ResNet18 și EfficientNet-B0. Utilizez setul de imagini PlantVillage. Pentru a reduce riscul de scurgere a datelor, păstrez partiția de test grupată după frunză și creez o partiție de validare care ține cont de identificatorii frunzelor. Augmentarea imaginilor se aplică numai datelor de antrenare.

Proiectul evaluează acuratețea și macro-F1, dar urmărește și dimensiunea modelului și timpul de inferență pe procesor. Include experimente de cuantizare dinamică și cuantizare statică INT8 prin ONNX Runtime. Modelele cuantizate sunt evaluate pe aceleași date de test, pentru a măsura eventualele pierderi de calitate.

Aplicația AgroEdge include încărcarea unei imagini, captarea fotografiilor cu camera, selectarea unui model local și un registru de observații. Calculatorul economic permite realizarea unor scenarii transparente, folosind costuri verificate local.

O limitare importantă este că imaginile PlantVillage nu reprezintă toate soiurile, camerele, condițiile de iluminare sau bolile întâlnite în câmpurile din Republica Moldova. Prin urmare, AgroEdge este un instrument preliminar de orientare, nu un diagnostic confirmat și nu oferă recomandări de pesticide. Este necesară validarea locală pe imagini independente, etichetate de specialiști.

După executarea experimentelor, voi prezenta rezultatele măsurate, voi explica dacă ipotezele au fost confirmate și voi discuta limitele și pașii următori.

Vă mulțumesc.
