def order_timeshifts(settings):

    # Setting of non-selected parameters and check of plausibility of manually set parameters
    # Calculation of the max model order if settings.maxorder is empty
    if settings['maxorder'] is None:
        settings['maxorder'] = round(settings['timeshifts'] * len(settings['channel']))

    # Calculation of the max timeshifts according to the maxorder
    if settings['timeshifts'] is None:
        settings['timeshifts'] = ((settings['maxorder']) * 2) / len(settings['channel'])

    return settings