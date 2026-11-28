"""Independent references, scenarios and accuracy budgets for joint_heston.

Nothing in ``validation.reference`` calls ``joint_heston`` numerics. The only
import is the ``Parameters`` data class, read field by field. A bug shared by
every library backend therefore cannot also hide in the reference.
"""
