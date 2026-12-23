# AgroEdge — bilingual three-minute pitch (preliminary measured results)

## English

Hello, I am Alexandru Arhirii from Orizont. My project, AgroEdge, investigates offline AI for preliminary crop-leaf screening and field scouting. A farmer may need to inspect many leaves in areas with limited internet access. The system flags possible conditions for human review, rather than prescribing treatment.

I compared MobileNetV3-Small, ResNet18 and EfficientNet-B0 on 38 PlantVillage classes. The preliminary experiment used 1,824 training images, 456 validation images and 608 held-out test images. Recorded leaf groups did not overlap across these splits. Each pretrained backbone was frozen and its classifier was trained for three epochs on a Tesla T4.

MobileNetV3-Small provided the best preliminary accuracy, 90.625%, and macro-F1, 0.9026. Its FP32 median CPU inference time was 9.295 milliseconds, compared with 74.907 for ResNet18 and 34.524 for EfficientNet-B0. Dynamic INT8 reduced MobileNet's serialized state size by 29.60% without lowering its macro-F1. Because our preliminary latency benchmark used only 30 images, and the change from 9.295 to 9.256 milliseconds is tiny, I cannot claim a reliable speed improvement. Static INT8 is a separate hypothesis that still requires execution.

The app contains local inference, an image upload and camera, demo images, a scouting log and an economic calculator. Published Moldovan advisory data suggest a general spray cost of 500 to 800 lei per hectare. Using a 650 lei midpoint and the 2026 minimum hourly wage, a hypothetical ten-hectare scenario with eight additional hours and an assumed 15% reduction gives an operating difference of 676.76 lei. This assumes independent agronomic approval; it is not measured savings or a recommendation.

The most important limitations are the balanced subset, controlled PlantVillage images, weak tomato-class recall and the uncompleted full-data and static INT8 experiments. My next step is to run full fine-tuning, test static quantization on training-only calibration and held-out evaluation, and validate independently on local farms.

AgroEdge is a research prototype. ChatGPT assisted software and documentation development, and I am responsible for explaining and independently verifying the work. Thank you.

## Română

Bună ziua, sunt Alexandru Arhirii, de la Orizont. Proiectul meu, AgroEdge, cercetează utilizarea inteligenței artificiale fără internet pentru examinarea preliminară a frunzelor și monitorizarea culturilor. Aplicația oferă un semnal pentru verificarea de către un specialist, nu un diagnostic definitiv și nu o recomandare de tratament.

Am comparat MobileNetV3-Small, ResNet18 și EfficientNet-B0 pe 38 de clase PlantVillage. Experimentul preliminar a utilizat 1.824 imagini de antrenare, 456 de validare și 608 de testare. Grupurile de frunze înregistrate nu se suprapun între partiții. Rețelele preantrenate au fost înghețate, iar clasificatoarele au fost antrenate timp de trei epoci pe un Tesla T4.

MobileNetV3-Small a obținut cea mai mare acuratețe preliminară, 90,625%, și macro-F1 de 0,9026. Timpul median FP32 pe procesor a fost de 9,295 milisecunde. Cuantizarea dinamică INT8 a redus dimensiunea stării serializate cu 29,60%, fără reducerea macro-F1. Diferența de latență este prea mică pentru a demonstra o accelerare, iar testul a folosit doar 30 de imagini. Cuantizarea statică INT8 rămâne o ipoteză de testat.

Aplicația include analiza locală, încărcarea și captarea imaginilor, exemple și un registru de observații. Pe baza estimării publicate în Moldova de 500–800 lei pe hectar pentru o stropire și a salariului minim orar, un scenariu ipotetic de zece hectare, cu opt ore de monitorizare suplimentară și o reducere presupusă de 15%, oferă o diferență operațională de 676,76 lei. Aceasta nu este o economie observată în teren și nu justifică reducerea tratamentelor.

Rezultatele provin dintr-un subset echilibrat, nu din fermele Moldovei. Două clase de tomate au avut sensibilitate redusă. Urmează antrenarea completă, testarea statică INT8 cu calibrare doar pe setul de antrenare și validarea locală independentă.

AgroEdge este un prototip de cercetare. ChatGPT a asistat elaborarea codului și documentației; responsabilitatea verificării și prezentării îmi aparține. Vă mulțumesc.
