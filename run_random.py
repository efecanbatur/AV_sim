import sys
import run

if __name__ == "__main__":
    if "--random" not in sys.argv and "--stochastic" not in sys.argv:
        sys.argv.insert(1, "--random")
    run.main()
