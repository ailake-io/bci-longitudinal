# Contribuindo com `bci-longitudinal`

## Fluxo de Branches

- **`main`**: branch estável de produção/releases (protegida — alterações entram exclusivamente via Pull Request).
- **`develop`**: branch ativa de integração e desenvolvimento contínuo.

### Passo a passo

1. Atualize `develop` e trabalhe diretamente nela (ou em uma branch de feature a partir de `develop`):
   ```bash
   git checkout develop
   git pull origin develop
   ```
2. Antes de fazer push, rode linter e testes localmente:
   ```bash
   uv run ruff check src tests
   uv run pytest
   ```
3. Quando a entrega em `develop` estiver validada pelo CI, abra um **Pull Request de `develop` → `main`**.
4. Após o merge em `main`, para publicar uma nova versão:
   ```bash
   git checkout main && git pull origin main
   git tag v0.x.y && git push origin v0.x.y
   ```
