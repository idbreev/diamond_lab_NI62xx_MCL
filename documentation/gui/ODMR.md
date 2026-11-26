# ODMR GUI {#odmrgui}


![ODMR window](images/odmrgui-capture-20150621132236-679-0.png "The main ODMR window")

## File

Not working yet

## Options

By choosing `Options` and `Settings` this window shows up:


![Settings window](images/odmrgui-capture-20150621132437-349-1.png "The settings window")
Here one can change the number of lines which are displayed in the matrix and the clock frequnecy.

### Hardware lock-in with an NI counter and a PulseBlaster

Open **Hardware lock-in** in the main ODMR window for an SRS list scan.
Flag 0 drives the laser and flag 1 (BNC1) drives the switch. Choose the
timing source that matches the cable at NI PFI9.

- **Separate marker (BNC3)** uses a cable from flag 3 to PFI9.
- **Split MW switch TTL** uses a BNC tee on flag 1. One leg goes to the
  switch control input and the other goes to PFI9. Keep the SRS microwave
  output on the RF path. Check that PFI9 sees at least 2.2 V high under
  the actual load. The NI uses its clock counter (Ctr2 in the lab config)
  to make a new sample train on each rising MW edge. Each block ends with a
  short closing MW pulse to latch the last count.

Flag 2 is the PicoHarp trigger. APD pulses go to their usual NI count inputs.

Set the acquisition rate and the lock-in rate in Hz. Each microwave half-cycle
must span a whole number of NI samples. For a 10,000 Hz acquisition clock,
available lock-in rates include 5,000 Hz, 2,500 Hz, about 1,667 Hz, and 1,250 Hz.
At 1,000 Hz, the NI takes five samples with the microwaves on and five with
them off. The pair count sets how many full cycles to collect at each frequency
in one sweep. The SRS steps once per frequency bin.

The readout delay shifts the count windows to follow the light response.
Its default is 800 ns. Edit **Delay (ns)**, or choose the APD that shows
a clear ODMR dip, enter the dip frequency in MHz and click **Measure delay**
with the scan stopped and the SRS output off. Qudi measures the light at
several points in the microwave cycle and fits the shift that gives the most
contrast. It shows the accepted shift and its resolution. A weak or ambiguous
signal leaves the old setting in place. The result can change with laser
power, microwave power or modulation rate. The default collection target is
8 seconds of complete cycles. Set `lockin_calibration_live_s` in the ODMR
interfuse config to collect more photons.
The shift keeps the full on and off windows, including the last off window.
It corrects a fixed time shift. A slow rise or fall can still reduce contrast.

For each APD and frequency bin the scan saves the on and off photon totals.
The change in percent is `100 * (on - off) / off`. A dip is negative. If the
off count is zero, the change is undefined and is saved as `nan`.
The NI reads short blocks. A missing or incomplete marker train gives a
console warning and stops the scan. Only complete sweeps enter the totals.

For a confocal ODMR map, Qudi writes each completed pixel to a
`lockin_spectra.tsv` file in the Confocal data folder. Each row gives the
position, APD, microwave frequency, on and off counts, and percent change.
The XY image shows the microwave-off count rate for each APD.

## Control elements

In the top two rows the frequency of the microwaves, their power, the mode (`Off` and Continues wave `CW`), the start frequency, the step width and the stop frequency can be changed.

The measurement can be started by clicking the `Run` radiobutton. It can be stopped anytime by clicking the `Idle` radiobutton.

Next to these radiobuttons the `Runtime` can be changed. The elapsed time is also shwon.

## Fitting

The data can be fitted. The first step is to choose a `FitFunction`. Currently there are `Lorentian` and `Double Lorentian` available.
The fit is executed after clicking the `Fit` button.
The fit can be executed during a scan as well as after it. The fit parameters are displayed in a text box.

## Image

The image shows the averaged data. It can be adjusted as described in Qudi Images.

## Matrix

Every line of the `Matrix` plot shows the result of a single scan. The number of lines can be changed in the `Settings` menu as explained above.
The colorbar on the right side can be used to change the colors in the matrix. It is also a Qudi Images.
