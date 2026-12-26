"""Autonomous Multi-Zone Commercial Greenhouse Climate & Energy Arbitrage domain.

Modules
-------
``config``     sites, zones, crop biology, envelope physics, the 10 parameters
``sources``    real-data connectors (weather, power prices, grid carbon, futures)
``physics``    greenhouse energy/mass balance and crop growth model
``economics``  tariffs, revenue, carbon accounting
``pipeline``   multi-source merge into the greenhouse master dataset
``surrogate``  ML surrogate that makes the optimisation loop interactive
``optimizer``  the economic profitability optimisation loop
``dashboard``  the Streamlit control-room UI
"""
