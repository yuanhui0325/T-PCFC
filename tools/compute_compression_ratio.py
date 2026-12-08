"""CR uses representation bytes under an explicit measurement convention."""
import argparse


def compression_ratio(uncompressed_bytes, representation_bytes):
    if uncompressed_bytes <= 0 or representation_bytes <= 0:
        raise ValueError("Volumes must be positive")
    return uncompressed_bytes / representation_bytes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--uncompressed_bytes", required=True, type=int)
    p.add_argument("--representation_bytes", required=True, type=int)
    p.add_argument(
        "--scope", required=True, choices=["scheme4_source", "schemes7_11_transmission"]
    )
    a = p.parse_args(argv)
    print(
        a.scope, "CR =", compression_ratio(a.uncompressed_bytes, a.representation_bytes)
    )


if __name__ == "__main__":
    main()
