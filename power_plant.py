import logging
import os
import inspect
import types
from pprint import pformat

from  ElectricBoogaloo import VoltageCalculator
from VoltageGenerator import VoltageGenerator

class PowerPlant():
    '''
    PowerPlant Class.
    
    This aptly named class is one of several classes that relate to
    the generation of voltage, except this one generates voltages
    for many clients, just like its civil corrollary.
    
    It's methods are made available across the network via the
    acquisition controller acqtl_itvg.py

    It also ports methods from the various VoltageCalculators it
    maintains internally and makes them available across the network
    as well.
    '''
    def __init__(self):
        '''
        Only a few definitions occur on initialization
        '''
        logging.debug('In the init method of the PowerPlant ITVG NDSP driver.')
        
        # Generators are specific only to a set of gridfiles.
        self.generators = {}
        
        # Calculators are specific to a particular electrode mapping.
        self.calculators = {}
        
        # Keeps track of whether any clients have connected.
        # Once they have, a calculator will be initialized and its methods
        # will be copied over.
        self.hasSession = False

    def define_session(self, alias = 'lincoln-standard', gridfilePath = '', scale=1e-6, order=2, fit_ranges=(5,10,5),
                       map='default'):
        '''
        A session definition includes a lookup alias to be used on 
        all subsequent calls to the power_plant's methods. It also
        accepts a gridfilePath, other parameters pertinent to the
        generator object which will load the gridfiles, and the 
        electrode mapping for this session.
        '''
        
        # If no gridfilePath provided, try to find Lincoln Standard gridfiles on this machine
        if gridfilePath == '':
            myCompName = os.environ['COMPUTERNAME']
            if myCompName.endswith('MITLL'):
                if os.name == 'nt':
                    gridfilePath = 'N:\\Programs\\Ions Share\\TrapFiles\\LL Standard Traps\\GridFiles'
                elif os.name == 'posix':
                    gridfilePath = '/home/ions/Documents/quanta-ndsp/ITVG/gridfiles/AngleTrap'
            else:
                logging.warning('no default grid path specified for voltage NDSPs on this machine.')
                return
        
        # See if these gridFiles and some other parameters relevant to their use correspond
        # to any already defined VoltageGenerators.
        if (gridfilePath,scale,order,fit_ranges) in self.generators.keys():
            thisGen = self.generators[(gridfilePath,scale,order,fit_ranges)]
            logging.info('Using already loaded VoltageGenerator for these gridFiles.')
        else:
            logging.info('Initializing a new VoltageGenerator for these grid files.')
            thisGen = VoltageGenerator(grid_path=gridfilePath, scale=scale, fit_ranges=fit_ranges, order=order)
            self.generators[(gridfilePath,scale,order,fit_ranges)] = thisGen
        
        # See if this session name already exists, otherwise create a calculator for it.
        if alias in self.calculators:
            if self.calculators[alias].generator != thisGen:
                logging.warning(f'The alias {alias} is already associated with a calculator whose settings may be different.'
                      ' Using the original calculator.')
        else:
            self.calculators[alias] = VoltageCalculator(thisGen,map)

        # First time a session is created, go through and pull all of that calculator's methods into
        # this powerplant object. This will allow clients to call any VoltageCalculator's methods
        # directly, but without having to hard-code a copy of all of them here in powerplant.
        # This will also allow methods to be seen with sipyco_rpctool list-method calls.
        if not self.hasSession:
            # Go through everything named in the calculator object
            for methodName in dir(self.calculators[alias]):
                # Skip anything private
                if methodName[0]=='_':
                    continue
                
                # Get a reference to the actual thing
                thisMethod = getattr(self.calculators[alias],methodName)

                # Skip if it isn't a callable method
                if not inspect.ismethod(thisMethod):
                    continue

                # The signature specifies what args one calls it with
                sig = inspect.signature(thisMethod)

                # args will be a comma separated arg list NOT enclosed in parenthesis
                # it will lack the initial 'self' keyword.
                args = str(sig)[1:-1]

                # args_no_kw will have kw arguments WITHOUT the '=default'
                args_no_kw = str(tuple(sig.parameters.keys())).replace("'","")

                # literal voodoo. Question it, and suffer the 4-hour debugging penalty for yourself.
                # Just kidding. tm is a python anonymous function which takes the same args as
                # the VoltageCalculator class method 'methodName', plus one more arg (alias).
                # tm then looks in this class's calculator list for the one specified by 'alias'
                # and evaluates it with the received parameters. For example, for methodName 
                # specify_mapping, tm will be the following:
                #
                # tm = lambda self,alias,map, fixed={}, rf={}:getattr(self.calculators[alias],"specify_mapping")(map, fixed, rf)
                #
                # Note that the appended arg list has to lack the '=defaults' since its a function call not a function
                # definition.
                #
                # I tried to avoid the eval call, but I couldn't get the methodName to be like fixed at this moment.
                # It is technically possible (https://stackoverflow.com/questions/1409295/set-function-signature-in-python)
                # But what I have here now is working.
                tm = eval('lambda self,alias,'+args+':getattr(self.calculators[alias],"'+methodName+'")'+args_no_kw)

                # Attach tm to this powerplant class. Note the types.MethodType function does
                # the important work of making tm a BOUND method of this powerplant instance,
                # so that external calls to tm will result in tm having access to THIS self
                # without 'self' needing to get passed.
                setattr(self,methodName,types.MethodType(tm,self))

                # Pass along the docs as well, if present.
                thisDoc = getattr(self.calculators[alias],methodName).__func__.__doc__
                if thisDoc == None:
                    continue

                # Append some info to the docs.
                thisDoc += '\n\talias argument should be your session name. See define_session.\n'
                getattr(self,methodName).__func__.__doc__ = thisDoc
            self.hasSession = True

    def sessions(self):
        """
        See a list of the sessions that are running.
        They are organized in a dictionary format showing both their 
        string alias and the grid files they are using.
        """
        return pformat({k:v.generator.grid_path for k,v in self.calculators.items()})

    # Expected by some acquisition controller machinery
    def _close(self):
        pass

    def start(self):
        pass
    