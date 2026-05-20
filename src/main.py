"""Interface de linha de comando para aplicar transformacoes e filtros.

Este modulo recebe a imagem de entrada, seleciona a tarefa informada por
argumento e salva a imagem processada no caminho de saida.
"""

import argparse
import os
import sys
from utils import display_results, load_image, save_image
from fourier import compute_angular_histogram, compute_fourier_transform
from transformation import apply_rotation, apply_scaling, apply_translation

def main():
    """Executa o fluxo principal da aplicacao via CLI.

    Configura e interpreta os argumentos, carrega a imagem de entrada,
    aplica a transformacao/filtro selecionado e salva o resultado.

    :returns: Nao retorna valor. O efeito e a escrita do arquivo de saida.
    """
    parser = argparse.ArgumentParser(description="MC920 - Trabalho 3")
    
    # Positional arguments for Input and Output paths
    parser.add_argument("input", help="Path to input PGM image")
    parser.add_argument("output", help="Path to save output PNG image")

    # Task selection argument
    parser.add_argument("--task", type=str, required=True,
                        choices=[
                            "fourier_transform",
                            "angular_histogram",
                            "transformation",
                            "rotation"
                        ],
                        help="Select the task to apply")

    # Optional flag to display results
    parser.add_argument("--display", action="store_true", help="Display original and processed images side-by-side")
    
    # Optional flag for colored mode
    parser.add_argument("--colored", action="store_true", help="Load image in color mode instead of monochromatic")

    args = parser.parse_args()

    if args.colored:
        img = load_image(args.input, monochromatic=False)
    else:
        img = load_image(args.input, monochromatic=True)
    
    output_path = os.path.join("output", args.output)

    if args.task == "fourier_transform":
        F_shifted, magnitude_spectrum = compute_fourier_transform(img)
        result = magnitude_spectrum
    elif args.task == "angular_histogram":
        F_shifted, _ = compute_fourier_transform(img)
        result = compute_angular_histogram(F_shifted, output_path=output_path, show=args.display)
    elif args.task == "transformation":
        # Generate the transformed spatial images
        img_translated = apply_translation(img)
        img_rotated = apply_rotation(img)
        img_scaled = apply_scaling(img)
        
        # Compute their Fourier transforms (reusing your Phase 1 function)
        _, spec_translated = compute_fourier_transform(img_translated)
        _, spec_rotated = compute_fourier_transform(img_rotated)
        _, spec_scaled = compute_fourier_transform(img_scaled)
        
        # Save the spatial images
        save_image(img_translated, "output", "trans_spatial_" + args.output)
        save_image(img_rotated, "output", "rot_spatial_" + args.output)
        save_image(img_scaled, "output", "scale_spatial_" + args.output)
        
        # Save their respective magnitude spectrums
        save_image(spec_translated, "output", "trans_spec_" + args.output)
        save_image(spec_rotated, "output", "rot_spec_" + args.output)
        save_image(spec_scaled, "output", "scale_spec_" + args.output)
        
        print("Task 3 completed. All transformed images and spectrums saved.")
        # Exit early so the default save logic at the bottom of main doesn't crash
        sys.exit(0)
    elif args.task == "rotation":
        #Usuario deve informar o angulo de rotacao
        angle = float(input("Enter the rotation angle in degrees (e.g., 45): "))
        result = apply_rotation(img, angle=angle)
    else:
        print("Invalid task.")
        sys.exit(1)

    if args.display and args.task != "angular_histogram":
        display_results(img, result, title=args.task)

    if args.task != "angular_histogram":
        save_image(result, "output", args.output)
    
    print("Processing completed successfully.")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
if __name__ == "__main__":
    main()
