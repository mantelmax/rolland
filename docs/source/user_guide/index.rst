User Guide
==========

Welcome to the **Rolland** User Guide. It explains what Rolland does, how the building blocks fit together and how to set up, run and evaluate a time-domain simulation of a railway track. Every chapter of the workflow states the **default values** that are assumed and the **options** you can choose.

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: 0. Overview
      :link: overview
      :link-type: doc

      What Rolland does, the workflow, the scope of the model, conventions and all defaults at a glance.

   .. grid-item-card:: 1. Build a Track
      :link: create_track
      :link-type: doc

      Define rail, pads, sleepers and ballast, assemble a track model and set up the computational domain with PML boundaries.

   .. grid-item-card:: 2. Excite the Track
      :link: excite_track
      :link-type: doc

      Define a stationary Gaussian impulse or a moving random force at the rail head.

   .. grid-item-card:: 3. Run the Simulation
      :link: run_simulation
      :link-type: doc

      Start the time-domain solver, choose where the response is recorded, and set time and step sizes.

   .. grid-item-card:: 4. Evaluate the Results
      :link: evaluate_results
      :link-type: doc

      Calculate mobility, receptance and accelerance, and the track decay rate (TDR).

   .. grid-item-card:: 5. Advanced Topics
      :link: advanced/index
      :link-type: doc

      Spatially varying tracks, moving excitation, validation against reference models and sound radiation.

.. toctree::
   :hidden:
   :maxdepth: 2

   overview
   create_track
   excite_track
   run_simulation
   evaluate_results
   advanced/index
   background/index
