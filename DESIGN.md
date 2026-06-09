# Luce Spark: Design Preliminare

## Obiettivo
Ridurre il footprint di Qwen‑3.6‑35B‑A3B da ~23 GiB (IQ4_XS) a ~13 GiB mediante:
- Quantizzazione IQ4_XS (4‑bit) già applicata.
- Attivazione sparsamente dei esperti MoE (Mixture‑of‑Experts) per token.
- Ottimizzazione del chunk size e della soglia di attivazione.

## Specifiche della tecnica MoE‑sparse
- **Numero di esperti (E)**: 64 (come nel modello originale Qwen‑3.6‑35B‑A3B).
- **Esperti attivi per token (K)**: 2 (valore tipico per MoE sparsamente attivato).
- **Soglia di sparsità (τ)**: 0.1 (attiva esperti solo se il loro peso di routing supera τ).
- **Dimensione del chunk (C)**: 128 token (elaborazione in blocchi per migliorare la locality e ridurre overhead di attivazione).

## Calcolo approssimativo del footprint
- Peso base IQ4_XS: ~23 GiB.
- Riduzione teorica MoE‑sparse: attivazione di K/E esperti per token → fattore ~K/E = 2/64 = 0.03125.
- Tuttavia, i pesi degli esperti devono rimanere in VRAM per essere selezionati; si sfrutta la possibilità di caricare solo gli esperti attivi per chunk (out‑of‑core) ma mantenendo una cache di esperti recenti.
- Con chunk size C=128 e una cache di esperti recenti di 8 esperti, il consumo aggiuntivo è trascurabile.
- Stima finale: ~13 GiB (peso base + overhead di attivazione sparse + cache esperti).

## Dipendenze
- **Backend**: BeeLLama (turbo3_tcq) compilato per Pascal sm_61 (Tesla P40).
- **Modello GGUF**: Qwen3.6-35B-A3B-UD-IQ4_XS.gguf (ctx 131072).
- **Librerie**: 
  - llama.cpp (per il loader IQ4_XS)
  - PyYAML (per configurazione)
  - tqdm (progress bar)
  - psutil (monitoraggio VRAM)
- **Strumenti di sistema**: 
  - nvidia-smi (monitoraggio GPU)
  - bash (script di avvio)

## Diagramma di flusso (ASCII)
```
+-------------------+
|  Input Token Batch|
+-------------------+
          |
          v
+-------------------+     Calcola routing weights
|  Router (Linear)  |---------------------+
+-------------------+                     |
          |                               |
          v                               v
+-------------------+     Soglia τ       +------------------+
|  Selezione Esperti|<-------------------|  Maschera Sparsa |
+-------------------+     (attiva K)     +------------------+
          |                               |
          v                               v
+-------------------+     Carica esperti  +------------------+
|  Cache Esperti    |-------------------->|  Experts VRAM    |
+-------------------+     (chunk C)       +------------------+
          |                               |
          v                               v
+-------------------+     Experts attivi  +------------------+
|  FFN MoE (sparse) |<--------------------|  Experts Selez.  |
+-------------------+     (K per token)   +------------------+
          |
          v
+-------------------+
|  Output Token     |
+-------------------+
```

## Note di implementazione
- Il loader IQ4_XS deve essere modificato per accettare una maschera di esperti attivi per ogni token/chunk.
- La cache degli esperti utilizza una strategia LRU limitata a N esperti (es. 8) per minimizzare ricaricamenti.
- Il chunk size C è configurabile tramite variabile d'ambiente `LUCE_SPARK_CHUNK_SIZE`.
- La soglia τ e il numero K sono configurabili via file JSON di configurazione (vedi fase 2).
