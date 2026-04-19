import numpy as np


def mshm_ssi_cov(data, settings, results, logs):
    if settings['redmethod'] == 1:
        # Use multiple workers, for faster calculations
        if settings['multicore'].lower() == 'yes':
            from mshm_ssi_cov_multi import mshm_ssi_cov_multi
            results, logs = mshm_ssi_cov_multi(data, settings, results, logs)
        else:
            from mshm_ssi_cov_single import mshm_ssi_cov_single
            results, logs = mshm_ssi_cov_single(data, settings, results, logs)
    else:
        if settings['multicore'].lower() == 'yes':
            from mshm_ssi_cov_2_multi import mshm_ssi_cov_2_multi
            results, logs = mshm_ssi_cov_2_multi(data, settings, results, logs)
        else:
            from mshm_ssi_cov_2_single import mshm_ssi_cov_2_single
            results, logs = mshm_ssi_cov_2_single(data, settings, results, logs)

    # Save specific Hankel data if option was chosen
    if settings['redmethod'] == 1:
        if settings['hankel_save'].lower() == 'yes':
            results['SingularValues'] = np.diag(results['S'])
            for field in ['S', 'U', 'V']:
                results.pop(field, None)
        else:
            results['SingularValues'] = np.diag(results['S'])
            for field in ['S', 'U', 'V', 'H0', 'H1']:
                results.pop(field, None)

    return results, logs