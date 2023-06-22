from  electric_boogaloo import ElectricBoogaloo
import json

class PowerPlant():
    
    def __init__(self):
        self.args_cache = set() #might not need we'll see
        self.inst_lookup = dict()

    def generate(self, json_str):

        #json_str = str(json.load(open(arg_path)))
        
        json_obj = json.loads(json_str)
        
        if json_str in self.args_cache:
            print("ITVG object with those arguments already instantiated... returning from the cache.")
            return self.inst_lookup[json_str]


        else:
            print("No preexisting ITVG object found with these arguments... instantiating a new one.") 
            new_inst = ElectricBoogaloo(json_obj)
            
            #store away
            self.inst_lookup[json_str] = new_inst
            self.args_cache.add(json_str)

            return new_inst

    def get_voltages(self, json_str, R, trap_freq, shims, T, readout):
        itvg_obj = self.generate(json_str)
        return itvg_obj.get_voltages(R, trap_freq, shims, T, readout)
    
    def get_args_cache(self):
        return self.args_cache

    def close(self):
        pass





        
