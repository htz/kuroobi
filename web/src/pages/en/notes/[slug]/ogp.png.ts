import { ogpPaths, ogpRoute } from '../../../../lib/ogp-route';

export const getStaticPaths = () => ogpPaths('en');
export const GET = ogpRoute('en');
