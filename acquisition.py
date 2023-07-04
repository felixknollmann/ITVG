'''
    Idea here is to have something which an NDSP can inherit to reference most of the code shared between NDSPs

'''
import argparse, logging
import socket
import os
from os.path import join, dirname, abspath, exists
import time

from sipyco.pc_rpc import simple_server_loop
from sipyco import common_args

#from dummy.driver import DummyController



if os.name=='nt':

    import ctypes
    from infi.systray import SysTrayIcon
    from sipyco.pc_rpc import Client
    from sipyco import sipyco_rpctool

elif os.name=='posix':
    import setproctitle




class Controller:

    def __init__(self,
                 driver=object, 
                 ip=-1,
                 port=3274,
                 descrip="Generic Title Case NDSP Summary.",
                 logLevel=logging.INFO):

        logName = descrip.replace(' ','-')+'-ndsp.log'
        logDir = join(dirname(abspath(__file__)),'Logs')
        if not exists(logDir):
            os.mkdir(logDir)
        self.logFile = join(logDir,logName)
        logging.basicConfig(filename=self.logFile, encoding='utf-8', level=logLevel, format='%(asctime)s %(message)s')
        logging.info('Initiating log in acquisition.py')

        self.driver = driver
        self.descrip=descrip
        if ip==-1:
            hostname = socket.gethostname()
            ip = socket.gethostbyname(hostname)
            logging.info('Assuming IP address returned by socket: ' + ip)
        self.ip = ip
        self.port = port
        
        if os.name=='posix':
            setproctitle.setproctitle(descrip.replace(' ','-'))

        self.startTime = time.asctime()



    def get_argparser(self):
        parser = argparse.ArgumentParser(
            description=self.descrip,
        )
        common_args.simple_network_args(
            parser,
            self.port, # Default port
        )
        parser.add_argument(
            "--ndsp-name",
            help="Name of NDSP server, used for data "+
                "collection by server to send to database",
            type=str,
            default=self.descrip.replace(' ','_')
        )
        common_args.verbosity_args(parser)

        # I'm making it a default for this aquisition controller to bind to the IP of its host computer.
        for action in parser._actions:
            if action.dest == 'bind':
                action.default = [self.ip]
        # It's possible to add more arguments here
        
        return parser

    def main(self):
        logging.debug('In the main method of acquisition.py')
        args = self.get_argparser().parse_args()
        #common_args.init_logger_from_args(args)
        dev = self.driver()
        dev.start()
        logging.debug('os.name is '+os.name+'.')
        if os.name=='nt':
            icon_path = os.path.join(os.path.dirname(__file__), "ndsp.ico")
            shutdown_called = False
            def on_quit(systray):
                try:
                    cl = Client(self.ip, self.port)
                    sipyco_rpctool.call_method(cl,'terminate','')
                    cl.close_rpc()
                except ConnectionRefusedError:
                    pass
                dev._close()


            def do_log(systray):
                ctypes.windll.user32.MessageBoxW(None, u"See " + self.logFile, u"About", 0)

            def on_about(systray):
                ctypes.windll.user32.MessageBoxW(None, u"Started " + self.startTime, u"About", 0)

            menu_options = (("Log", None, do_log),
                            ("About", None, on_about))

            systray = SysTrayIcon(icon_path, self.descrip+' NDSP', menu_options, on_quit)
            logging.debug('Starting systray')
            systray.start()

        try:
            simple_server_loop(
                {args.ndsp_name: dev},
                common_args.bind_address_from_args(args),
                args.port,
            )
        except OSError as ose:
            if ose.strerror.find('error while attempting to bind')>-1:
                # can i do something to find and kill the existing loop?
                print('An existing aquisition controller may be running in the background.')
                logging.warning('Unable to bind port, likely another controller running.')
                logging.exception(ose)
                raise
        finally:
            logging.debug('in aquisition parent "finally" of main')
            dev._close()
            systray.shutdown()