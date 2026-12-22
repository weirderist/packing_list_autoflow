# Packing List Autoflow

Reads photos of handwritten packing lists and enters them into the ERP, in batches, on ordinary Windows PCs.
No AI service and no paid service: everything is read on the PC.

**Status:** in development, not ready for use.

- A sheet is entered only when every check passes: carton numbers, cartons x pieces, page total, box weights, and the order in the ERP.
- A sheet with a doubt is skipped and given back with the reason. The rest of the batch carries on.

## Development (Windows, Python 3.14)

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

Photos, order data, logins and ERP addresses are never committed.
