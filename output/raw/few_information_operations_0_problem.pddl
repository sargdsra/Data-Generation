(define (problem information-operations-01)
  (:domain information_operations)
  (:objects
    cyber-team-1 - team
    node-1 node-2 node-3 - node
    asset-keyring - info-asset
  )
  (:init
    (at cyber-team-1 node-1)
    (link-up node-1 node-2)
    (link-up node-2 node-3)
    (compromised node-2)
    (asset-at asset-keyring node-3)
  )
  (:goal (and (secured node-2) (data-extracted asset-keyring)))
)