import os
import click
from .pipeline import run_pipeline

@click.command()
@click.option("--input", "input_path", required=True, type=click.Path(exists=True),
              help="Chemin du fichier Excel (.xlsb/.xlsx) à traiter.")
@click.option("--output-dir", required=False, default="outputs", show_default=True,
              type=click.Path(file_okay=False), help="Dossier de sortie (CSV + résumé JSON).")
@click.option("--sheet", required=False, default=None, help="Nom d'onglet si nécessaire.")
def main(input_path: str, output_dir: str, sheet: str | None) -> None:
    os.environ["PYTHONHASHSEED"] = "0"  # reproducibility
    out_csv = run_pipeline(input_path=input_path, output_dir=output_dir, sheet=sheet)
    click.echo(f"✅ Terminé. Résultat : {out_csv}")

if __name__ == "__main__":
    main()
