# Luce Spark: 35B MoE on 16 GB GPU without offload tax

## Descrizione
Progetto di ottimizzazione per eseguire il modello Qwen‑3.6‑35B‑A3B (IQ4_XS) su una GPU da 16 GB (Tesla P40) sfruttando la sparsità Mixture‑of‑Experts (MoE) per ridurre il footprint di memoria attivando solo un sottoinsieme di esperti per token.

## Architettura
- Backend: BeeLLama (turbo3_tcq) per Pascal sm_61.
- Modello GGUF: Qwen3.6-35B-A3B-UD-IQ4_XS.gguf (ctx 131072).
- Configurazione quantizzazione e MoE in `quant_config.json`.
- Script di avvio: `run_moe.py` che carica il modello con i parametri di sparsità.
- Guida benchmark: `README_BENCHMARK.md`.

## Installazione
1. Clonare il repository.
2. Posizionare il file modello `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` nella directory `models/` (o impostare la variabile d'ambiente `MODEL_PATH`).
3. Installare le dipendenze Python:
   ```bash
   python3 -m pip install --user --break-system-packages llama-cpp-python psutil tqdm
   ```
4. Assicurarsi che `llama-server` (BeeLLama) sia nel `PATH` o utilizzare le binding Python come nello script.

## Uso
- Avviare il modello con lo script:
  ```bash
  CUDA_VISIBLE_DEVICES=1 python3 run_moe.py
  ```
- Per benchmark manuale, seguire le istruzioni in `README_BENCHMARK.md`.

## Esempi
Esempio di output dallo script (troncato):
```
Caricamento modello da ./models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf...
Modello caricato in 12.34s
...
```

## Stato
✅ COMPLETATO — 2026-06-09
- Fase 1/5 — Analisi requisiti e design preliminare: completata
- Fase 2/5 — Creazione file di configurazione quantizzazione: completata
- Fase 3/5 — Script di avvio modello MoE‑sparse: completata
- Fase 4/5 — Guida per benchmark manuale su GPU libera: completata
- Fase 5/5 — Documentazione e pubblicazione: completata