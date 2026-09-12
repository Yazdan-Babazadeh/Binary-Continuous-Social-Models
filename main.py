"""Command-line entry point for the four cleaned analysis figures."""
import argparse
from figure_1 import generate_figure as figure_1
from figure_2 import generate_figure as figure_2
from figure_3 import generate_figure as figure_3
from figure_4 import generate_figure as figure_4

FIGURES={"1":figure_1,"2":figure_2,"3":figure_3,"4":figure_4}

def main():
    parser=argparse.ArgumentParser(description="Generate Binary-Continuous-Social-Models analyses.")
    parser.add_argument("--figure",choices=["1","2","3","4"],required=True)
    parser.add_argument("--repetitions",type=int,default=None,
                        help="Override stochastic repetitions for figures 2 or 4.")
    args=parser.parse_args()
    if args.figure in {"2","4"} and args.repetitions is not None:
        FIGURES[args.figure](repetitions=args.repetitions)
    else:
        FIGURES[args.figure]()

if __name__=="__main__": main()
