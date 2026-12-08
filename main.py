"""Ponto de entrada do CardioRisk AI.

Uso:
    python main.py            -> Treina (se necessário) e abre a interface web Gradio.
    python main.py --treinar  -> Reexecuta o treinamento comparativo e gera novos gráficos.
    python main.py --somente-treinar -> Executa apenas o pipeline experimental sem abrir a UI.
"""

import argparse

from src.treinamento import CAMINHO_MELHOR_MODELO, treinar_e_avaliar


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CardioRisk AI — Avaliação de Risco Cardiovascular com ML"
    )
    parser.add_argument(
        "--treinar",
        action="store_true",
        help="Força o retreinamento dos modelos antes de iniciar a interface web.",
    )
    parser.add_argument(
        "--somente-treinar",
        action="store_true",
        help="Executa apenas o treinamento, métricas e gráficos (sem abrir a interface).",
    )
    args = parser.parse_args()

    if args.treinar or args.somente_treinar or not CAMINHO_MELHOR_MODELO.exists():
        treinar_e_avaliar()

    if not args.somente_treinar:
        from src.app import iniciar_app

        print("\nIniciando a interface web do CardioRisk AI...")
        iniciar_app()


if __name__ == "__main__":
    main()
