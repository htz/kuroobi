//! What the solver orders moves and seeds its windows with.

#[cfg(not(feature = "nnue-order"))]
pub use crate::linear::Linear as OrderEval;

#[cfg(feature = "nnue-order")]
pub use nnue_order::OrderEval;

#[cfg(feature = "nnue-order")]
mod nnue_order {
    use crate::board::Board;
    use crate::color::Color;
    use crate::nnue::Nnue;
    use crate::pattern_index::{PatternIndexer, PatternIndices};
    use std::sync::Arc;

    /// The order network orders positions with this many empties or fewer; 18 and 22 were slower on FFO 40-59.
    #[cfg(feature = "order-nnue")]
    pub const ORDER_NNUE_MAX_EMPTIES: u8 = 20;

    /// The NNUE standing in for the linear evaluator, for builds that ship one model.
    pub struct OrderEval {
        nn: Arc<Nnue>,
        #[cfg(feature = "order-nnue")]
        order: Option<Arc<crate::nnue::OrderNnue>>,
    }

    impl OrderEval {
        pub fn new(nn: Arc<Nnue>) -> OrderEval {
            OrderEval {
                nn,
                #[cfg(feature = "order-nnue")]
                order: None,
            }
        }

        /// Orders up to [`ORDER_NNUE_MAX_EMPTIES`] with `order`, which must read the search's indices (`NNUE_TIED_PATTERNS`).
        #[cfg(feature = "order-nnue")]
        pub fn with_order_nnue(nn: Arc<Nnue>, order: Arc<crate::nnue::OrderNnue>) -> OrderEval {
            OrderEval {
                nn,
                order: Some(order),
            }
        }

        pub fn indexer(&self) -> &PatternIndexer {
            self.nn.indexer()
        }

        pub fn eval_indices(&self, board: &Board, indices: &PatternIndices) -> f32 {
            #[cfg(feature = "order-nnue")]
            if let Some(order) = self
                .order
                .as_deref()
                .filter(|_| board.empty_count() <= ORDER_NNUE_MAX_EMPTIES)
            {
                return order.eval_from_indices(indices, board);
            }
            self.nn.eval_from_indices(indices, board)
        }

        pub fn eval_order_bb(
            &self,
            player: u64,
            opponent: u64,
            color: Color,
            indices: &PatternIndices,
        ) -> f32 {
            let black = matches!(color, Color::Black);
            let mut b = Board::new();
            b.black = if black { player } else { opponent };
            b.white = if black { opponent } else { player };
            b.player = color;
            b.empty_count = 64 - (player | opponent).count_ones() as u8;
            self.eval_indices(&b, indices)
        }
    }
}
