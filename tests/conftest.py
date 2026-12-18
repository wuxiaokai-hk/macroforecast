"""pytest options: --messy also runs the end-to-end runs on the messy data (several minutes)."""


def pytest_addoption(parser):
    parser.addoption("--messy", action="store_true", help="run the end-to-end cases on the messy data (slow)")
    parser.addoption("--messy-oos", action="store_true", help="with --messy: also run the out-of-sample test")
