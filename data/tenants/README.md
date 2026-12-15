# Tenant data (Section 11)

Sample documents for the multi-tenant demo. Each folder is ingested for one tenant and group:

| Folder | Tenant | Group | Who can read it |
|---|---|---|---|
| `data/sample/` | northwind | everyone | every Northwind user |
| `northwind_hr/` | northwind | hr | Northwind users in the `hr` group (alice) |
| `bramblewood/` | bramblewood | everyone | every Bramblewood user (carol), and nobody at Northwind |

```bash
uv run python -m app.cli ingest                                   # data/sample → northwind
uv run python -m app.cli ingest data/tenants/northwind_hr --tenant northwind --group hr
uv run python -m app.cli ingest data/tenants/bramblewood --tenant bramblewood
```

Bramblewood Studio and Northwind are fictional companies. All names and numbers are made up.
