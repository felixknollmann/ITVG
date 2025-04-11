:: Batch Script for activating and running aquisition controller for ITVG
:: to get this to run on start-up WITHOUT logging in, use the "task scheduler".
::  https://www.wintips.org/how-to-start-a-program-at-startup-with-task-scheduler/
:: At Lincoln, use the option that doesn't require login password but limits access to "local resources"

:: Trying to add sleep in case that helps with hangups on reboot
sleep 5

echo off
:: can be run from anywhere.
pushd "%~dp0"
cd ..
set http_proxy=llproxy.llan.ll.mit.edu:8080
set https_proxy=llproxy.llan.ll.mit.edu:8080
:: don't leave off 'start' it is necessary for the script to continue without waiting for completion
:: pythonw runs python script without a window.
start pythonw aqctl_itvg.py
echo This script has attempted to start the Ion Trap Voltage Generation (ITVG) Powerplant.
timeout 5