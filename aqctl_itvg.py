#!/usr/bin/env python3
# Written by D. Reens; 

import acquisition

from power_plant import PowerPlant

aqctl = acquisition.Controller(
    driver=PowerPlant, 
    descrip="Ion Trap Voltage Generation",
    port=3275,
    )

aqctl.main()
