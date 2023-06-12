#!/usr/bin/env python3

# Written by J. Stuart; based on the Novatech 409B Controller; thanks, Joe!

import argparse, logging, sys, os

from electric_boogaloo import ElectricBoogaloo
#from artiq.protocols.pc_rpc import simple_server_loop
from sipyco.pc_rpc import simple_server_loop
from sipyco import common_args
from artiq.tools import *

logger = logging.getLogger(__name__)

def get_argparser():

    parser = argparse.ArgumentParser(
        description="ARTIQ controller for ITVG (Voltage Generator)",
    )
    common_args.simple_network_args(parser, 3278)

    parser.add_argument(
        "--name",
        help="Experiment to run ITVG NDSP on.",
    )
    parser.add_argument(
        "--port",
        help="Port for talking to NDSP",
    )
    parser.add_argument(
        "--path",
        help="Path to json file containing instantiation arguments",
    )

    common_args.verbosity_args(parser)
    return parser

def main():
    args = get_argparser().parse_args()
    #init_logger(args)
    common_args.init_logger_from_args(args)

    dev = ElectricBoogaloo(args.path)

    try:
        simple_server_loop(
            {"ITVG": dev}, common_args.bind_address_from_args(args), args.port)
    finally:
        dev.close()

if __name__ == "__main__":
    main()